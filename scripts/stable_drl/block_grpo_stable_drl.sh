#!/bin/bash

#SBATCH --job-name=block_grpo_stable_drl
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

# Block-GRPO: dLLM predicts block size (1-token prefix) + StableDRL (SPG/SNIS).
# For the external memory-bank variant, use block_memory_stable_drl.sh instead.
# Edit #SBATCH for your cluster. Activate conda env before running locally.

set -euo pipefail

_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../../env_common.sh
source "${_SCRIPT_DIR}/../../env_common.sh"

echo "Saving to $BASE_DATA"
export WANDB_DIR="${WANDB_DIR:-$BASE_DATA}"

export LOGDIR=$BASE_DATA/block_grpo/logs
mkdir -p $LOGDIR

export WANDB_PROJECT="${WANDB_PROJECT:-block_grpo_stable_drl}"
# export WANDB_MODE=offline
# export WANDB_DISABLED=false

# Model (LLaDA / LLaDA2 / SDAR / TraDo / Dream — set MODEL_NAME)
MODEL_NAME="${MODEL_NAME:-GSAI-ML/LLaDA-8B-Instruct}"

case "$MODEL_NAME" in
  inclusionAI/LLaDA2*|JetLM/SDAR*|Gen-Verse/TraDo*|Gen-Verse/SDAR*|Dream-org/Dream*)
    ATTN_IMPL="sdpa" ;;
  *)
    ATTN_IMPL="${ATTN_IMPL:-flash_attention_2}" ;;
esac

# Multi-domain training by default. Single-domain: BLOCK_GRPO_SINGLE_DOMAIN=gsm8k
BLOCK_GRPO_DOMAINS="${BLOCK_GRPO_DOMAINS:-gsm8k,math,countdown,sudoku,kodcode,knights_and_knaves}"
BLOCK_GRPO_SINGLE_DOMAIN="${BLOCK_GRPO_SINGLE_DOMAIN:-}"
# In-training eval (defaults differ from train domains — fewer, faster benchmarks).
if [ -n "$BLOCK_GRPO_SINGLE_DOMAIN" ]; then
  BLOCK_GRPO_EVAL_DOMAINS="${BLOCK_GRPO_EVAL_DOMAINS:-$BLOCK_GRPO_SINGLE_DOMAIN}"
else
  BLOCK_GRPO_EVAL_DOMAINS="${BLOCK_GRPO_EVAL_DOMAINS:-$BLOCK_GRPO_DOMAINS}"
fi
# --dataset only used when block_grpo_eval_domains unset and single-domain training.
DATASET="${DATASET:-gsm8k}"

# Block-GRPO hyperparameters (dLLM-predicted block size, no external memory)
BLOCK_GRPO_CANDIDATES="1,4,8,16,32,64"
BLOCK_GRPO_EFFICIENCY_WEIGHT="${BLOCK_GRPO_EFFICIENCY_WEIGHT:-0.1}"
BLOCK_GRPO_GROUP_STRATIFY=true
BLOCK_GRPO_TEACHER_FORCE=true
# Eval/infer: if size token is not a recognizable digit, default block size (snapped to candidates)
BLOCK_GRPO_INFER_FALLBACK="${BLOCK_GRPO_INFER_FALLBACK:-8}"
# Body must divide all candidates (LCM=64); 258 = up to 2 size tokens + 256 body
MAX_COMPLETION_LENGTH="${MAX_COMPLETION_LENGTH:-258}"

# GPUs: set CUDA_VISIBLE_DEVICES and NUM_PROCESSES to the same count (3 or 4 OK).
# TRL: (per_device_train_batch_size * num_processes) % num_generations == 0
# Default num_generations=6 from rl/train.yaml → 12×3=36, 12×4=48 both divisible by 6.
PER_DEVICE_TRAIN_BS="${PER_DEVICE_TRAIN_BS:-12}"
PER_DEVICE_EVAL_BS="${PER_DEVICE_EVAL_BS:-12}"
GRAD_ACCUM="${GRAD_ACCUM:-1}"
NUM_PROCESSES="${NUM_PROCESSES:-1}"

RUN_NAME="${RUN_NAME:-block_grpo_stable_drl}"
SAFE_MODEL_NAME=$(echo "$MODEL_NAME" | tr '/' '-')
RL_RUN_NAME=${RUN_NAME}_${SAFE_MODEL_NAME}

EXTRA_ARGS=()
case "$MODEL_NAME" in
  JetLM/SDAR*|Gen-Verse/TraDo*)
  # SDAR / TraDo: smaller generation chunks are more stable under RL.
    EXTRA_ARGS+=(--generation_batch_size 1)
    ;;
esac

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" accelerate launch \
  --config_file "rl/accelerate.yaml" \
  --num_processes "$NUM_PROCESSES" \
  --main_process_port $((RANDOM % 10000 + 20000)) rl/run_train.py \
  --config "rl/train.yaml" \
  --model_path "$MODEL_NAME" \
  --attn_implementation "$ATTN_IMPL" \
  --dataset "$DATASET" \
  --trainer_type block_grpo_stable_drl \
  --use_block_grpo true \
  --block_grpo_domains "$BLOCK_GRPO_DOMAINS" \
  ${BLOCK_GRPO_SINGLE_DOMAIN:+--block_grpo_single_domain "$BLOCK_GRPO_SINGLE_DOMAIN"} \
  --block_grpo_eval_domains "$BLOCK_GRPO_EVAL_DOMAINS" \
  --max_completion_length "$MAX_COMPLETION_LENGTH" \
  --block_grpo_block_size_candidates "$BLOCK_GRPO_CANDIDATES" \
  --block_grpo_efficiency_weight "$BLOCK_GRPO_EFFICIENCY_WEIGHT" \
  ${BLOCK_GRPO_GROUP_STRATIFY:+--block_grpo_group_stratify true} \
  ${BLOCK_GRPO_TEACHER_FORCE:+--block_grpo_teacher_force_size_token true} \
  --block_grpo_infer_fallback_block_size "$BLOCK_GRPO_INFER_FALLBACK" \
  --per_device_train_batch_size "$PER_DEVICE_TRAIN_BS" \
  --per_device_eval_batch_size "$PER_DEVICE_EVAL_BS" \
  --gradient_accumulation_steps "$GRAD_ACCUM" \
  --run_name "$RL_RUN_NAME" \
  --wandb_project "$WANDB_PROJECT" \
  --log_completions true \
  --output_dir "checkpoints/${RUN_NAME}/${SAFE_MODEL_NAME}" \
  "${EXTRA_ARGS[@]}" \
  2>&1 | tee -a "$LOGDIR/$RUN_NAME.log"

