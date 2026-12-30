#!/bin/bash

#SBATCH --job-name=hiblock_stable_drl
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

# HiBlock: dLLM predicts a decimal block-size prefix + StableDRL (SPG/SNIS).
# Edit #SBATCH for your cluster. Activate conda env before running locally.

set -euo pipefail

_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../../env_common.sh
source "${_SCRIPT_DIR}/../../env_common.sh"

echo "Saving to $BASE_DATA"
export WANDB_DIR="${WANDB_DIR:-$BASE_DATA}"

export LOGDIR=$BASE_DATA/hiblock/logs
mkdir -p $LOGDIR

export WANDB_PROJECT="${WANDB_PROJECT:-hiblock_stable_drl}"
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

# Multi-domain training by default. Single-domain: HIBLOCK_SINGLE_DOMAIN=gsm8k
HIBLOCK_DOMAINS="${HIBLOCK_DOMAINS:-gsm8k,math,countdown,sudoku,kodcode,knights_and_knaves}"
HIBLOCK_SINGLE_DOMAIN="${HIBLOCK_SINGLE_DOMAIN:-}"

# Leave-one-domain-out: drop the target from training. Checkpoint selection stays on the
# source domains, so the target is measured at test time only.
HIBLOCK_LEAVE_OUT="${HIBLOCK_LEAVE_OUT:-}"
if [ -n "$HIBLOCK_LEAVE_OUT" ]; then
  HIBLOCK_DOMAINS=$(echo "$HIBLOCK_DOMAINS" | tr ',' '\n' | grep -vx "$HIBLOCK_LEAVE_OUT" | paste -sd, -)
  HIBLOCK_EVAL_DOMAINS="${HIBLOCK_EVAL_DOMAINS:-$HIBLOCK_DOMAINS}"
  [ -n "$HIBLOCK_DOMAINS" ] || { echo "HIBLOCK_LEAVE_OUT removed every domain" >&2; exit 1; }
  echo "[HiBlock] leave-one-domain-out: train on $HIBLOCK_DOMAINS, held out $HIBLOCK_LEAVE_OUT"
fi
# In-training eval (defaults differ from train domains — fewer, faster benchmarks).
if [ -n "$HIBLOCK_SINGLE_DOMAIN" ]; then
  HIBLOCK_EVAL_DOMAINS="${HIBLOCK_EVAL_DOMAINS:-$HIBLOCK_SINGLE_DOMAIN}"
else
  HIBLOCK_EVAL_DOMAINS="${HIBLOCK_EVAL_DOMAINS:-$HIBLOCK_DOMAINS}"
fi
# --dataset only used when hiblock_eval_domains unset and single-domain training.
DATASET="${DATASET:-gsm8k}"

# HiBlock hyperparameters (dLLM-predicted block size, no external memory)
HIBLOCK_CANDIDATES="${HIBLOCK_CANDIDATES:-4,8,16,32,64,128}"
HIBLOCK_EFFICIENCY_WEIGHT="${HIBLOCK_EFFICIENCY_WEIGHT:-0.3}"
BETA="${BETA:-0.0}"
STABLE_DRL_ADVANTAGE_MODE="${STABLE_DRL_ADVANTAGE_MODE:-grpo_std}"
HIBLOCK_EFFICIENCY_MODE="${HIBLOCK_EFFICIENCY_MODE:-legacy_linear}"
HIBLOCK_EFFICIENCY_WARMUP_STEPS="${HIBLOCK_EFFICIENCY_WARMUP_STEPS:-0}"
HIBLOCK_MIN_PROMPT_LENGTH="${HIBLOCK_MIN_PROMPT_LENGTH:-0}"
export BLOCKR1_HELDOUT_FRACTION="${BLOCKR1_HELDOUT_FRACTION:-0.1}"
HIBLOCK_GROUP_STRATIFY=true
HIBLOCK_TEACHER_FORCE=true
# Eval/infer: if size token is not a recognizable digit, default block size (snapped to candidates)
HIBLOCK_INFER_FALLBACK="${HIBLOCK_INFER_FALLBACK:-8}"
# Body must divide all candidates (LCM=128); 259 = three size-prefix tokens plus a 256-token body
MAX_COMPLETION_LENGTH="${MAX_COMPLETION_LENGTH:-259}"

# GPUs: set CUDA_VISIBLE_DEVICES and NUM_PROCESSES to the same count (3 or 4 OK).
# TRL: (per_device_train_batch_size * num_processes) % num_generations == 0
# Default num_generations=6 from rl/train.yaml → 12×3=36, 12×4=48 both divisible by 6.
PER_DEVICE_TRAIN_BS="${PER_DEVICE_TRAIN_BS:-12}"
PER_DEVICE_EVAL_BS="${PER_DEVICE_EVAL_BS:-12}"
GRAD_ACCUM="${GRAD_ACCUM:-1}"
NUM_PROCESSES="${NUM_PROCESSES:-1}"

RUN_NAME="${RUN_NAME:-hiblock_stable_drl}"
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
  --trainer_type hiblock_stable_drl \
  --use_hiblock true \
  --hiblock_domains "$HIBLOCK_DOMAINS" \
  ${HIBLOCK_SINGLE_DOMAIN:+--hiblock_single_domain "$HIBLOCK_SINGLE_DOMAIN"} \
  --hiblock_eval_domains "$HIBLOCK_EVAL_DOMAINS" \
  --max_completion_length "$MAX_COMPLETION_LENGTH" \
  --hiblock_block_size_candidates "$HIBLOCK_CANDIDATES" \
  --hiblock_efficiency_mode "$HIBLOCK_EFFICIENCY_MODE" \
  --hiblock_efficiency_warmup_steps "$HIBLOCK_EFFICIENCY_WARMUP_STEPS" \
  --hiblock_min_prompt_length "$HIBLOCK_MIN_PROMPT_LENGTH" \
  --hiblock_efficiency_weight "$HIBLOCK_EFFICIENCY_WEIGHT" \
  --beta "$BETA" \
  --stable_drl_advantage_mode "$STABLE_DRL_ADVANTAGE_MODE" \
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
  "${EXTRA_ARGS[@]}" \
  2>&1 | tee -a "$LOGDIR/$RUN_NAME.log"

