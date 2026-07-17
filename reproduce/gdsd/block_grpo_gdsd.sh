#!/bin/bash
# Block-GRPO + GDSD.

set -euo pipefail

_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../../env_common.sh
source "${_SCRIPT_DIR}/../../env_common.sh"

export LOGDIR="${LOGDIR:-$BASE_DATA/gdsd/logs}"
mkdir -p "$LOGDIR"
export WANDB_PROJECT="${WANDB_PROJECT:-block_grpo_gdsd}"

MODEL_NAME="${MODEL_NAME:-GSAI-ML/LLaDA-8B-Instruct}"
BLOCK_GRPO_DOMAINS="${BLOCK_GRPO_DOMAINS:-gsm8k,math,countdown,sudoku}"
BLOCK_GRPO_SINGLE_DOMAIN="${BLOCK_GRPO_SINGLE_DOMAIN:-}"
DATASET="${DATASET:-gsm8k}"
NUM_ITER="${NUM_ITER:-8}"
NUM_MC="${NUM_MC:-1}"
PSI="${PSI:-10.0}"
EPSILON="${EPSILON:-0.0004}"
BETA_KL="${BETA_KL:-0.001}"
DIFFUSION_STEPS="${DIFFUSION_STEPS:-256}"
TEMPERATURE="${TEMPERATURE:-1.0}"
MAX_COMPLETION_LENGTH="${MAX_COMPLETION_LENGTH:-258}"
BLOCK_GRPO_CANDIDATES="1,4,8,16,32,64"
# GDSD-TLC does 2 forwards/MC: keep batch modest on 1×48GB.
# TRL: (PER_DEVICE_TRAIN_BS * NUM_PROCESSES) % NUM_GENERATIONS == 0
NUM_GENERATIONS="${NUM_GENERATIONS:-6}"
PER_DEVICE_TRAIN_BS="${PER_DEVICE_TRAIN_BS:-6}"
PER_DEVICE_EVAL_BS="${PER_DEVICE_EVAL_BS:-6}"
GRAD_ACCUM="${GRAD_ACCUM:-2}"
GENERATION_BATCH_SIZE="${GENERATION_BATCH_SIZE:-6}"
NUM_PROCESSES="${NUM_PROCESSES:-1}"

case "$MODEL_NAME" in
  inclusionAI/LLaDA2*|JetLM/SDAR*|Gen-Verse/TraDo*|Dream-org/Dream*)
    ATTN_IMPL="sdpa" ;;
  *)
    ATTN_IMPL="${ATTN_IMPL:-flash_attention_2}" ;;
esac

RUN_NAME="${RUN_NAME:-block_grpo_gdsd}"
SAFE_MODEL_NAME=$(echo "$MODEL_NAME" | tr '/' '-')

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" accelerate launch \
  --config_file "rl/accelerate.yaml" \
  --num_processes "$NUM_PROCESSES" \
  --main_process_port $((RANDOM % 10000 + 20000)) rl/run_train.py \
  --config "rl/train.yaml" \
  --model_path "$MODEL_NAME" \
  --attn_implementation "$ATTN_IMPL" \
  --dataset "$DATASET" \
  --trainer_type block_grpo_gdsd \
  --use_block_grpo true \
  --block_grpo_domains "$BLOCK_GRPO_DOMAINS" \
  ${BLOCK_GRPO_SINGLE_DOMAIN:+--block_grpo_single_domain "$BLOCK_GRPO_SINGLE_DOMAIN"} \
  --max_completion_length "$MAX_COMPLETION_LENGTH" \
  --block_grpo_block_size_candidates "$BLOCK_GRPO_CANDIDATES" \
  --gdsd_psi "$PSI" \
  --gdsd_num_mc "$NUM_MC" \
  --gdsd_use_tlc true \
  --gdsd_leave_one_out true \
  --scale_rewards false \
  --epsilon "$EPSILON" \
  --beta "$BETA_KL" \
  --temperature "$TEMPERATURE" \
  --diffusion_steps "$DIFFUSION_STEPS" \
  --num_iterations "$NUM_ITER" \
  --num_generations "$NUM_GENERATIONS" \
  --per_device_train_batch_size "$PER_DEVICE_TRAIN_BS" \
  --per_device_eval_batch_size "$PER_DEVICE_EVAL_BS" \
  --gradient_accumulation_steps "$GRAD_ACCUM" \
  --generation_batch_size "$GENERATION_BATCH_SIZE" \
  --run_name "${RUN_NAME}_${SAFE_MODEL_NAME}" \
  --wandb_project "$WANDB_PROJECT" \
  --output_dir "checkpoints/${RUN_NAME}/${SAFE_MODEL_NAME}" \
  2>&1 | tee -a "$LOGDIR/$RUN_NAME.log"
