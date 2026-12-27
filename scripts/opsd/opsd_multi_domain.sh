#!/bin/bash
# Multi-domain OPSD (without Block-GRPO). Uses --opsd_domains like block_grpo_domains.

set -euo pipefail

_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${_SCRIPT_DIR}/../../env_common.sh"

export LOGDIR="${LOGDIR:-$BASE_DATA/opsd/logs}"
mkdir -p "$LOGDIR"

MODEL_NAME="${MODEL_NAME:-GSAI-ML/LLaDA-8B-Instruct}"
OPSD_DOMAINS="${OPSD_DOMAINS:-gsm8k,math,countdown,sudoku,kodcode,knights_and_knaves}"
NUM_ITER="${NUM_ITER:-12}"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" accelerate launch \
  --config_file "rl/accelerate.yaml" \
  --num_processes "${NUM_PROCESSES:-1}" \
  --main_process_port $((RANDOM % 10000 + 20000)) rl/run_train.py \
  --config "rl/train.yaml" \
  --model_path "$MODEL_NAME" \
  --dataset gsm8k \
  --trainer_type opsd \
  --opsd_domains "$OPSD_DOMAINS" \
  --num_iterations "$NUM_ITER" \
  --opsd_batch_divide "$NUM_ITER" \
  --num_generations 1 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 1 \
  --run_name "opsd_multi_$(echo "$MODEL_NAME" | tr '/' '-')" \
  --output_dir "checkpoints/opsd_multi/$(echo "$MODEL_NAME" | tr '/' '-')" \
  2>&1 | tee -a "$LOGDIR/opsd_multi.log"
