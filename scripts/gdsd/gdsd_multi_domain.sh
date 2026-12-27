#!/bin/bash
# Multi-domain GDSD via --gdsd_domains.

set -euo pipefail

_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${_SCRIPT_DIR}/../../env_common.sh"

export LOGDIR="${LOGDIR:-$BASE_DATA/gdsd/logs}"
mkdir -p "$LOGDIR"
export WANDB_PROJECT="${WANDB_PROJECT:-gdsd_multi}"

MODEL_NAME="${MODEL_NAME:-GSAI-ML/LLaDA-8B-Instruct}"
GDSD_DOMAINS="${GDSD_DOMAINS:-gsm8k,math,countdown,sudoku,kodcode,knights_and_knaves}"
NUM_ITER="${NUM_ITER:-8}"
NUM_MC="${NUM_MC:-2}"
PSI="${PSI:-10.0}"
EPSILON="${EPSILON:-0.0004}"
BETA_KL="${BETA_KL:-0.001}"
DIFFUSION_STEPS="${DIFFUSION_STEPS:-256}"
TEMPERATURE="${TEMPERATURE:-1.0}"
NUM_GENERATIONS="${NUM_GENERATIONS:-6}"
PER_DEVICE_TRAIN_BS="${PER_DEVICE_TRAIN_BS:-6}"
GRAD_ACCUM="${GRAD_ACCUM:-2}"

case "$MODEL_NAME" in
  inclusionAI/LLaDA2*|JetLM/SDAR*|Gen-Verse/TraDo*|Dream-org/Dream*)
    ATTN_IMPL="sdpa" ;;
  *)
    ATTN_IMPL="${ATTN_IMPL:-flash_attention_2}" ;;
esac

SAFE_MODEL_NAME=$(echo "$MODEL_NAME" | tr '/' '-')

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" accelerate launch \
  --config_file "rl/accelerate.yaml" \
  --num_processes "${NUM_PROCESSES:-1}" \
  --main_process_port $((RANDOM % 10000 + 20000)) rl/run_train.py \
  --config "rl/train.yaml" \
  --model_path "$MODEL_NAME" \
  --attn_implementation "$ATTN_IMPL" \
  --dataset gsm8k \
  --trainer_type gdsd \
  --gdsd_domains "$GDSD_DOMAINS" \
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
  --gradient_accumulation_steps "$GRAD_ACCUM" \
  --run_name "gdsd_multi_${SAFE_MODEL_NAME}" \
  --wandb_project "$WANDB_PROJECT" \
  --output_dir "checkpoints/gdsd_multi/${SAFE_MODEL_NAME}" \
  2>&1 | tee -a "$LOGDIR/gdsd_multi.log"
