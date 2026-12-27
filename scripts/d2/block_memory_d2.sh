#!/bin/bash

#SBATCH --job-name=block_memory_d2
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

# Block-Memory (external memory bank) + d2-StepMerge base algorithm.

_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../../env_common.sh
source "${_SCRIPT_DIR}/../../env_common.sh"

module --ignore_cache load gcc/12.3.0
module --ignore_cache load cuda/12.2.0

export BASE_DATA="${BASE_DATA:-data}"
echo "Saving to $BASE_DATA"

export HF_DATASETS_CACHE=$BASE_DATA/cache_hugg
export HF_HOME=$BASE_DATA/cache_hugg
export HF_HUB_CACHE=$BASE_DATA/cache_hugg
export WANDB_DIR=$BASE_DATA

export LOGDIR=$BASE_DATA/block_memory/logs
mkdir -p $LOGDIR

export WANDB_PROJECT=block_memory_d2
export WANDB_MODE=offline
export WANDB_DISABLED=false

MODEL_NAME=GSAI-ML/LLaDA-8B-Instruct

D2_N="${D2_N:-8}"
GRAD_ACCUM="${GRAD_ACCUM:-16}"

BLOCK_MEMORY_DOMAINS="${BLOCK_MEMORY_DOMAINS:-gsm8k,math,countdown,sudoku,kodcode,knights_and_knaves}"
DATASET="${DATASET:-gsm8k}"

BLOCK_MEMORY_CANDIDATES="1,4,8,16,32,64"
BLOCK_MEMORY_LR=0.1
BLOCK_MEMORY_EPS=0.1
BLOCK_MEMORY_TEMP=1.0
BLOCK_MEMORY_LAMBDA_Z=1.0
BLOCK_MEMORY_CLIP_EPS=0.2
BLOCK_MEMORY_GROUP_STRATIFY=true

RUN_NAME=block_memory_d2_${DATASET}
SAFE_MODEL_NAME=$(echo "$MODEL_NAME" | tr '/' '-')
RL_RUN_NAME=${RUN_NAME}_${SAFE_MODEL_NAME}

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}" accelerate launch \
  --config_file "rl/accelerate.yaml" \
  --num_processes "${NUM_PROCESSES:-4}" \
  --main_process_port $((RANDOM % 10000 + 20000)) rl/run_train.py \
  --config "rl/train.yaml" \
  --model_path "$MODEL_NAME" \
  --dataset "$DATASET" \
  --trainer_type block_memory_d2 \
  --d2_N "$D2_N" \
  --gradient_accumulation_steps "$GRAD_ACCUM" \
  --use_block_memory true \
  --block_memory_domains "$BLOCK_MEMORY_DOMAINS" \
  --block_grpo_block_size_candidates "$BLOCK_MEMORY_CANDIDATES" \
  --block_grpo_memory_lr "$BLOCK_MEMORY_LR" \
  --block_grpo_exploration_rate "$BLOCK_MEMORY_EPS" \
  --block_grpo_temperature "$BLOCK_MEMORY_TEMP" \
  --block_grpo_lambda_z "$BLOCK_MEMORY_LAMBDA_Z" \
  --block_grpo_clip_eps "$BLOCK_MEMORY_CLIP_EPS" \
  ${BLOCK_MEMORY_GROUP_STRATIFY:+--block_grpo_group_stratify true} \
  --run_name "$RL_RUN_NAME" \
  --wandb_project "$WANDB_PROJECT" \
  --log_completions true \
  --output_dir "checkpoints/${RUN_NAME}/${SAFE_MODEL_NAME}" \
  2>&1 | tee -a "$LOGDIR/$RUN_NAME.log"
