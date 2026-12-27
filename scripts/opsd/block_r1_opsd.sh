#!/bin/bash
# Block-R1 offline JSONL + OPSD (per-sample br1_best_block_size).
# Must use run_block_r1.py + block_r1_opsd (not run_multi_train / r1_opsd).

set -euo pipefail

_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../../env_common.sh
source "${_SCRIPT_DIR}/../../env_common.sh"

export LOGDIR="${LOGDIR:-$BASE_DATA/opsd/logs}"
mkdir -p "$LOGDIR"
export WANDB_PROJECT="${WANDB_PROJECT:-block_r1_opsd}"

MODEL_NAME="${MODEL_NAME:-GSAI-ML/LLaDA-8B-Instruct}"
BLOCK_R1_TRAIN_JSONL="${BLOCK_R1_TRAIN_JSONL:-${REPO_ROOT}/dataset/multi/block_r1_A_gt_B_multi_train/train.jsonl}"
R1_DOMAINS="${R1_DOMAINS:-gsm8k,math,countdown,sudoku,kodcode,knights_and_knaves}"

NUM_ITER="${NUM_ITER:-12}"
NUM_GENERATIONS="${NUM_GENERATIONS:-6}"
NUM_PROCESSES="${NUM_PROCESSES:-4}"

RUN_NAME="${RUN_NAME:-block_r1_opsd_multi}"
SAFE_MODEL_NAME=$(echo "$MODEL_NAME" | tr '/' '-')
RL_RUN_NAME="${RUN_NAME}_${SAFE_MODEL_NAME}"

case "$MODEL_NAME" in
  inclusionAI/LLaDA2*|JetLM/SDAR*|Gen-Verse/TraDo*|Gen-Verse/SDAR*|Dream-org/Dream*)
    ATTN_IMPL="sdpa" ;;
  *)
    ATTN_IMPL="flash_attention_2" ;;
esac

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}" accelerate launch \
  --config_file "rl/accelerate.yaml" \
  --num_processes "$NUM_PROCESSES" \
  --main_process_port $((RANDOM % 10000 + 20000)) rl/run_block_r1.py \
  --config "rl/train.yaml" \
  --model_path "$MODEL_NAME" \
  --dataset gsm8k \
  --trainer_type block_r1_opsd \
  --num_iterations "$NUM_ITER" \
  --opsd_batch_divide "$NUM_ITER" \
  --num_generations "$NUM_GENERATIONS" \
  --use_r1 true \
  --use_block_r1_dataset true \
  --block_r1_train_jsonl "$BLOCK_R1_TRAIN_JSONL" \
  --r1_domains "$R1_DOMAINS" \
  --run_name "$RL_RUN_NAME" \
  --wandb_project "$WANDB_PROJECT" \
  --log_completions true \
  --attn_implementation "$ATTN_IMPL" \
  --output_dir "checkpoints/${RUN_NAME}/${SAFE_MODEL_NAME}" \
  2>&1 | tee -a "$LOGDIR/block_r1_opsd.log"
