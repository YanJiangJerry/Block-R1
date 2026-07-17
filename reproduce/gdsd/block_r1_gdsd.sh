#!/bin/bash
# Block-R1 + GDSD — per-sample br1_best_block_size from offline JSONL.

set -euo pipefail

_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../../env_common.sh
source "${_SCRIPT_DIR}/../../env_common.sh"

export LOGDIR="${LOGDIR:-$BASE_DATA/gdsd/logs}"
mkdir -p "$LOGDIR"
export WANDB_PROJECT="${WANDB_PROJECT:-block_r1_gdsd}"

MODEL_NAME="${MODEL_NAME:-GSAI-ML/LLaDA-8B-Instruct}"
BLOCK_R1_TRAIN_JSONL="${BLOCK_R1_TRAIN_JSONL:-${REPO_ROOT}/dataset/multi/block_r1_A_gt_B_multi_train/train.jsonl}"
R1_DOMAINS="${R1_DOMAINS:-gsm8k,math,countdown,sudoku,kodcode,knights_and_knaves}"

NUM_ITER="${NUM_ITER:-8}"
NUM_MC="${NUM_MC:-2}"
PSI="${PSI:-10.0}"
EPSILON="${EPSILON:-0.0004}"
BETA_KL="${BETA_KL:-0.001}"
DIFFUSION_STEPS="${DIFFUSION_STEPS:-256}"
TEMPERATURE="${TEMPERATURE:-1.0}"
NUM_GENERATIONS="${NUM_GENERATIONS:-6}"
NUM_PROCESSES="${NUM_PROCESSES:-4}"

RUN_NAME="${RUN_NAME:-block_r1_gdsd_multi}"
SAFE_MODEL_NAME=$(echo "$MODEL_NAME" | tr '/' '-')
RL_RUN_NAME="${RUN_NAME}_${SAFE_MODEL_NAME}"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}" accelerate launch \
  --config_file "rl/accelerate.yaml" \
  --num_processes "$NUM_PROCESSES" \
  --main_process_port $((RANDOM % 10000 + 20000)) rl/run_block_r1.py \
  --config "rl/train.yaml" \
  --model_path "$MODEL_NAME" \
  --dataset gsm8k \
  --trainer_type block_r1_gdsd \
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
  --use_r1 true \
  --use_block_r1_dataset true \
  --block_r1_train_jsonl "$BLOCK_R1_TRAIN_JSONL" \
  --r1_domains "$R1_DOMAINS" \
  --run_name "$RL_RUN_NAME" \
  --wandb_project "$WANDB_PROJECT" \
  --log_completions true \
  --output_dir "checkpoints/${RUN_NAME}/${SAFE_MODEL_NAME}" \
  2>&1 | tee -a "$LOGDIR/block_r1_gdsd.log"
