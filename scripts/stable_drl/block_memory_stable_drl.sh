#!/bin/bash

#SBATCH --job-name=block_memory_stable_drl
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=200G
#SBATCH --time=160:00:00
#SBATCH --partition=<YOUR_PARTITION>
#SBATCH --qos=<YOUR_QOS>
#SBATCH --gres=gpu:4
#SBATCH --account=<YOUR_ACCOUNT>
#SBATCH -o ./logs/%A.output
#SBATCH -e ./logs/%A.error

# Block-Memory (external memory bank) + RL.

set -euo pipefail

_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../../env_common.sh
source "${_SCRIPT_DIR}/../../env_common.sh"

echo "Saving to $BASE_DATA"
export WANDB_DIR="${WANDB_DIR:-$BASE_DATA}"

export LOGDIR=$BASE_DATA/block_memory/logs
mkdir -p $LOGDIR

export WANDB_PROJECT=block_memory_stable_drl

MODEL_NAME=GSAI-ML/LLaDA-8B-Instruct

BLOCK_MEMORY_DOMAINS="${BLOCK_MEMORY_DOMAINS:-gsm8k,math,countdown,sudoku,kodcode,knights_and_knaves}"
BLOCK_MEMORY_EVAL_DOMAINS="${BLOCK_MEMORY_EVAL_DOMAINS:-$BLOCK_MEMORY_DOMAINS}"
DATASET="${DATASET:-gsm8k}"

BLOCK_MEMORY_CANDIDATES="${BLOCK_MEMORY_CANDIDATES:-1,4,8,16,32,64}"
BLOCK_MEMORY_LR=0.1
BLOCK_MEMORY_EPS=0.1
BLOCK_MEMORY_TEMP=1.0
BLOCK_MEMORY_LAMBDA_Z=1.0
BLOCK_MEMORY_CLIP_EPS=0.2
BLOCK_MEMORY_GROUP_STRATIFY=true

PER_DEVICE_TRAIN_BS="${PER_DEVICE_TRAIN_BS:-6}"
PER_DEVICE_EVAL_BS="${PER_DEVICE_EVAL_BS:-6}"
GRAD_ACCUM="${GRAD_ACCUM:-2}"

RUN_NAME=block_memory_stable_drl
SAFE_MODEL_NAME=$(echo "$MODEL_NAME" | tr '/' '-')
RL_RUN_NAME=${RUN_NAME}_${SAFE_MODEL_NAME}

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" accelerate launch \
  --config_file "rl/accelerate.yaml" \
  --num_processes "${NUM_PROCESSES:-1}" \
  --main_process_port $((RANDOM % 10000 + 20000)) rl/run_train.py \
  --config "rl/train.yaml" \
  --model_path "$MODEL_NAME" \
  --dataset "$DATASET" \
  --trainer_type block_memory_stable_drl \
  --use_block_memory true \
  --block_grpo_domains "$BLOCK_MEMORY_DOMAINS" \
  --block_grpo_eval_domains "$BLOCK_MEMORY_EVAL_DOMAINS" \
  --block_grpo_block_size_candidates "$BLOCK_MEMORY_CANDIDATES" \
  --block_grpo_lr "$BLOCK_MEMORY_LR" \
  --block_grpo_exploration_rate "$BLOCK_MEMORY_EPS" \
  --block_grpo_temperature "$BLOCK_MEMORY_TEMP" \
  --block_grpo_lambda_z "$BLOCK_MEMORY_LAMBDA_Z" \
  --block_grpo_clip_eps "$BLOCK_MEMORY_CLIP_EPS" \
  ${BLOCK_MEMORY_GROUP_STRATIFY:+--block_grpo_group_stratify true} \
  --per_device_train_batch_size "$PER_DEVICE_TRAIN_BS" \
  --per_device_eval_batch_size "$PER_DEVICE_EVAL_BS" \
  --gradient_accumulation_steps "$GRAD_ACCUM" \
  --run_name "$RL_RUN_NAME" \
  --wandb_project "$WANDB_PROJECT" \
  --log_completions true \
  --output_dir "checkpoints/${RUN_NAME}/${SAFE_MODEL_NAME}" \
  2>&1 | tee -a "$LOGDIR/$RUN_NAME.log"
