#!/bin/bash

#SBATCH --job-name=hiblock_just_grpo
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

# HiBlock: dLLM predicts block size (1-token prefix) + JustGRPO base algorithm.
# Edit #SBATCH for your cluster. Activate conda env before running locally.

set -euo pipefail

_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../../env_common.sh
source "${_SCRIPT_DIR}/../../env_common.sh"

echo "Saving to $BASE_DATA"
export WANDB_DIR="${WANDB_DIR:-$BASE_DATA}"

export LOGDIR=$BASE_DATA/hiblock/logs
mkdir -p $LOGDIR

export WANDB_PROJECT="${WANDB_PROJECT:-hiblock_just_grpo}"
# export WANDB_MODE=offline
# export WANDB_DISABLED=false

MODEL_NAME="${MODEL_NAME:-GSAI-ML/LLaDA-8B-Instruct}"

case "$MODEL_NAME" in
  inclusionAI/LLaDA2*|JetLM/SDAR*|Gen-Verse/TraDo*|Gen-Verse/SDAR*|Dream-org/Dream*)
    ATTN_IMPL="sdpa" ;;
  *)
    ATTN_IMPL="${ATTN_IMPL:-flash_attention_2}" ;;
esac

HIBLOCK_DOMAINS="${HIBLOCK_DOMAINS:-gsm8k,math,countdown,sudoku,kodcode,knights_and_knaves}"
HIBLOCK_SINGLE_DOMAIN="${HIBLOCK_SINGLE_DOMAIN:-}"
if [ -n "$HIBLOCK_SINGLE_DOMAIN" ]; then
  HIBLOCK_EVAL_DOMAINS="${HIBLOCK_EVAL_DOMAINS:-$HIBLOCK_SINGLE_DOMAIN}"
else
  HIBLOCK_EVAL_DOMAINS="${HIBLOCK_EVAL_DOMAINS:-$HIBLOCK_DOMAINS}"
fi
DATASET="${DATASET:-gsm8k}"

HIBLOCK_CANDIDATES="${HIBLOCK_CANDIDATES:-1,4,8,16,32,64}"
HIBLOCK_EFFICIENCY_WEIGHT="${HIBLOCK_EFFICIENCY_WEIGHT:-0.1}"
HIBLOCK_GROUP_STRATIFY=true
HIBLOCK_TEACHER_FORCE=true
HIBLOCK_INFER_FALLBACK="${HIBLOCK_INFER_FALLBACK:-8}"
MAX_COMPLETION_LENGTH="${MAX_COMPLETION_LENGTH:-258}"

PER_DEVICE_TRAIN_BS="${PER_DEVICE_TRAIN_BS:-6}"
PER_DEVICE_EVAL_BS="${PER_DEVICE_EVAL_BS:-6}"
GRAD_ACCUM="${GRAD_ACCUM:-2}"
NUM_ITER="${NUM_ITER:-12}"

RUN_NAME="${RUN_NAME:-hiblock_just_grpo}"
SAFE_MODEL_NAME=$(echo "$MODEL_NAME" | tr '/' '-')
RL_RUN_NAME=${RUN_NAME}_${SAFE_MODEL_NAME}

EXTRA_ARGS=()
case "$MODEL_NAME" in
  JetLM/SDAR*|Gen-Verse/TraDo*)
    EXTRA_ARGS+=(--generation_batch_size 1)
    ;;
esac

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" accelerate launch \
  --config_file "rl/accelerate.yaml" \
  --num_processes "${NUM_PROCESSES:-1}" \
  --main_process_port $((RANDOM % 10000 + 20000)) rl/run_train.py \
  --config "rl/train.yaml" \
  --model_path "$MODEL_NAME" \
  --attn_implementation "$ATTN_IMPL" \
  --num_iterations "$NUM_ITER" \
  --dataset "$DATASET" \
  --trainer_type hiblock_just_grpo \
  --use_hiblock true \
  --hiblock_domains "$HIBLOCK_DOMAINS" \
  ${HIBLOCK_SINGLE_DOMAIN:+--hiblock_single_domain "$HIBLOCK_SINGLE_DOMAIN"} \
  --hiblock_eval_domains "$HIBLOCK_EVAL_DOMAINS" \
  --max_completion_length "$MAX_COMPLETION_LENGTH" \
  --hiblock_block_size_candidates "$HIBLOCK_CANDIDATES" \
  --hiblock_efficiency_weight "$HIBLOCK_EFFICIENCY_WEIGHT" \
  ${HIBLOCK_GROUP_STRATIFY:+--hiblock_group_stratify true} \
  ${HIBLOCK_TEACHER_FORCE:+--hiblock_teacher_force_size_token true} \
  --hiblock_infer_fallback_block_size "$HIBLOCK_INFER_FALLBACK" \
  --per_device_train_batch_size "$PER_DEVICE_TRAIN_BS" \
  --per_device_eval_batch_size "$PER_DEVICE_EVAL_BS" \
  --gradient_accumulation_steps "$GRAD_ACCUM" \
  --run_name "$RL_RUN_NAME" \
  --wandb_project "$WANDB_PROJECT" \
  --log_completions true \
  --output_dir "checkpoints/${RUN_NAME}/${SAFE_MODEL_NAME}" \
  --beta 0 \
  --sync_ref_model false \
  --random_masking false \
  --just_grpo_rollout_block_length "${JUST_GRPO_ROLLOUT_BLOCK_LENGTH:-1}" \
  "${EXTRA_ARGS[@]}" \
  2>&1 | tee -a "$LOGDIR/$RUN_NAME.log"
