#!/bin/bash
# Block-Memory (external memory bank) + JustGRPO base algorithm.

#SBATCH --job-name=block_memory_just_grpo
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

_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../../env_common.sh
source "${_SCRIPT_DIR}/../../env_common.sh"

export BASE_DATA="${BASE_DATA:-data}"
export HF_DATASETS_CACHE=$BASE_DATA/cache_hugg
export HF_HOME=$BASE_DATA/cache_hugg
export HF_HUB_CACHE=$BASE_DATA/cache_hugg
export WANDB_DIR=$BASE_DATA
export LOGDIR=$BASE_DATA/block_memory/logs
mkdir -p "$LOGDIR"
export WANDB_PROJECT="${WANDB_PROJECT:-block_memory_just_grpo}"
export WANDB_MODE=offline
export WANDB_DISABLED=false

MODEL_NAME="${MODEL_NAME:-GSAI-ML/LLaDA-8B-Instruct}"

case "$MODEL_NAME" in
  inclusionAI/LLaDA2*|JetLM/SDAR*|Gen-Verse/TraDo*|Gen-Verse/SDAR*|Dream-org/Dream*)
    ATTN_IMPL="sdpa" ;;
  *)
    ATTN_IMPL="flash_attention_2" ;;
esac

BLOCK_MEMORY_DOMAINS="${BLOCK_MEMORY_DOMAINS:-gsm8k,math,countdown,sudoku,kodcode,knights_and_knaves}"
BLOCK_MEMORY_CANDIDATES="${BLOCK_MEMORY_CANDIDATES:-1,4,8,16,32,64}"
BLOCK_MEMORY_LR="${BLOCK_MEMORY_LR:-0.1}"
BLOCK_MEMORY_EPS="${BLOCK_MEMORY_EPS:-0.1}"
BLOCK_MEMORY_TEMP="${BLOCK_MEMORY_TEMP:-1.0}"
BLOCK_MEMORY_LAMBDA_Z="${BLOCK_MEMORY_LAMBDA_Z:-1.0}"
BLOCK_MEMORY_CLIP_EPS="${BLOCK_MEMORY_CLIP_EPS:-0.2}"

RUN_NAME=block_memory_just_grpo_multi_domain
NUM_ITER="${NUM_ITER:-12}"
SAFE_MODEL_NAME=$(echo "$MODEL_NAME" | tr '/' '-')
RL_RUN_NAME=${RUN_NAME}_${SAFE_MODEL_NAME}

cd "$(dirname "${BASH_SOURCE[0]}")/../.." || exit 1

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}" accelerate launch \
  --config_file "rl/accelerate.yaml" \
  --num_processes "${NUM_PROCESSES:-4}" \
  --main_process_port $((RANDOM % 10000 + 20000)) rl/run_train.py \
  --config "rl/train.yaml" \
  --model_path "$MODEL_NAME" \
  --num_iterations "$NUM_ITER" \
  --dataset gsm8k \
  --trainer_type block_memory_just_grpo \
  --use_block_memory true \
  --block_memory_domains "$BLOCK_MEMORY_DOMAINS" \
  --block_grpo_block_size_candidates "$BLOCK_MEMORY_CANDIDATES" \
  --block_grpo_memory_lr "$BLOCK_MEMORY_LR" \
  --block_grpo_exploration_rate "$BLOCK_MEMORY_EPS" \
  --block_grpo_temperature "$BLOCK_MEMORY_TEMP" \
  --block_grpo_lambda_z "$BLOCK_MEMORY_LAMBDA_Z" \
  --block_grpo_clip_eps "$BLOCK_MEMORY_CLIP_EPS" \
  --run_name "$RL_RUN_NAME" \
  --wandb_project "$WANDB_PROJECT" \
  --output_dir "checkpoints/${RUN_NAME}/${SAFE_MODEL_NAME}" \
  --attn_implementation "$ATTN_IMPL" \
  --beta 0 \
  --sync_ref_model false \
  --random_masking false \
  --just_grpo_rollout_block_length "${JUST_GRPO_ROLLOUT_BLOCK_LENGTH:-1}" \
  2>&1 | tee -a "$LOGDIR/$RUN_NAME.log"
