#!/bin/bash
# Block-Memory + OPSD (external memory bank + JSD self-distillation).

set -euo pipefail

_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../../env_common.sh
source "${_SCRIPT_DIR}/../../env_common.sh"

export LOGDIR="${LOGDIR:-$BASE_DATA/opsd/logs}"
mkdir -p "$LOGDIR"
export WANDB_PROJECT="${WANDB_PROJECT:-block_memory_opsd}"

MODEL_NAME="${MODEL_NAME:-GSAI-ML/LLaDA-8B-Instruct}"
DATASET="${DATASET:-gsm8k}"
NUM_ITER="${NUM_ITER:-12}"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" accelerate launch \
  --config_file "rl/accelerate.yaml" \
  --num_processes "${NUM_PROCESSES:-1}" \
  --main_process_port $((RANDOM % 10000 + 20000)) rl/run_train.py \
  --config "rl/train.yaml" \
  --model_path "$MODEL_NAME" \
  --dataset "$DATASET" \
  --trainer_type block_memory_opsd \
  --use_block_memory true \
  --num_iterations "$NUM_ITER" \
  --opsd_batch_divide "$NUM_ITER" \
  --num_generations 1 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 1 \
  --run_name "block_memory_opsd_${DATASET}" \
  --wandb_project "$WANDB_PROJECT" \
  --output_dir "checkpoints/block_memory_opsd_${DATASET}/$(echo "$MODEL_NAME" | tr '/' '-')" \
  2>&1 | tee -a "$LOGDIR/block_memory_opsd.log"
