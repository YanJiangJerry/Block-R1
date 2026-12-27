#!/bin/bash
# HiBlock + OPSD (block size prefix + JSD self-distillation).

set -euo pipefail

_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../../env_common.sh
source "${_SCRIPT_DIR}/../../env_common.sh"

export LOGDIR="${LOGDIR:-$BASE_DATA/opsd/logs}"
mkdir -p "$LOGDIR"
export WANDB_PROJECT="${WANDB_PROJECT:-hiblock_opsd}"

MODEL_NAME="${MODEL_NAME:-GSAI-ML/LLaDA-8B-Instruct}"
HIBLOCK_DOMAINS="${HIBLOCK_DOMAINS:-gsm8k,math,countdown,sudoku}"
HIBLOCK_SINGLE_DOMAIN="${HIBLOCK_SINGLE_DOMAIN:-}"
DATASET="${DATASET:-gsm8k}"
NUM_ITER="${NUM_ITER:-12}"
OPSD_BATCH_DIVIDE="${OPSD_BATCH_DIVIDE:-$NUM_ITER}"
MAX_COMPLETION_LENGTH="${MAX_COMPLETION_LENGTH:-258}"
HIBLOCK_CANDIDATES="1,4,8,16,32,64"

case "$MODEL_NAME" in
  inclusionAI/LLaDA2*|JetLM/SDAR*|Gen-Verse/TraDo*|Dream-org/Dream*)
    ATTN_IMPL="sdpa" ;;
  *)
    ATTN_IMPL="${ATTN_IMPL:-flash_attention_2}" ;;
esac

PER_DEVICE_TRAIN_BS="${PER_DEVICE_TRAIN_BS:-1}"
PER_DEVICE_EVAL_BS="${PER_DEVICE_EVAL_BS:-4}"
GRAD_ACCUM="${GRAD_ACCUM:-1}"

RUN_NAME="${RUN_NAME:-hiblock_opsd}"
SAFE_MODEL_NAME=$(echo "$MODEL_NAME" | tr '/' '-')

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" accelerate launch \
  --config_file "rl/accelerate.yaml" \
  --num_processes "${NUM_PROCESSES:-1}" \
  --main_process_port $((RANDOM % 10000 + 20000)) rl/run_train.py \
  --config "rl/train.yaml" \
  --model_path "$MODEL_NAME" \
  --attn_implementation "$ATTN_IMPL" \
  --dataset "$DATASET" \
  --trainer_type hiblock_opsd \
  --use_hiblock true \
  --hiblock_domains "$HIBLOCK_DOMAINS" \
  ${HIBLOCK_SINGLE_DOMAIN:+--hiblock_single_domain "$HIBLOCK_SINGLE_DOMAIN"} \
  --max_completion_length "$MAX_COMPLETION_LENGTH" \
  --hiblock_block_size_candidates "$HIBLOCK_CANDIDATES" \
  --num_iterations "$NUM_ITER" \
  --opsd_batch_divide "$OPSD_BATCH_DIVIDE" \
  --num_generations 1 \
  --per_device_train_batch_size "$PER_DEVICE_TRAIN_BS" \
  --per_device_eval_batch_size "$PER_DEVICE_EVAL_BS" \
  --gradient_accumulation_steps "$GRAD_ACCUM" \
  --run_name "${RUN_NAME}_${SAFE_MODEL_NAME}" \
  --wandb_project "$WANDB_PROJECT" \
  --output_dir "checkpoints/${RUN_NAME}/${SAFE_MODEL_NAME}" \
  2>&1 | tee -a "$LOGDIR/$RUN_NAME.log"
