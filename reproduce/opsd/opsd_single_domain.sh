#!/bin/bash
# OPSD (On-policy Self-distillation) — single-domain sweep.
# Runs one trainer job per domain (no --opsd_domains mixing).
#
# Usage (from repo root):
#   bash run/opsd/opsd_gsm8k.sh
#   OPSD_DOMAINS=gsm8k,math bash run/opsd/opsd_gsm8k.sh
#   DATASET=gsm8k bash run/opsd/opsd_gsm8k.sh   # alias: single domain only
#
# Env:
#   OPSD_DOMAINS        — comma-separated domains (default: d-OPSD core + kodcode/knights)
#   DATASET             — if set, overrides OPSD_DOMAINS to this one domain
#   CONTINUE_ON_ERROR   — 1 = keep going after a failed domain (default: 1)

set -euo pipefail

_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${_SCRIPT_DIR}/../.." && pwd)"
cd "$REPO_ROOT"

# shellcheck source=../../env_common.sh
source "${_SCRIPT_DIR}/../../env_common.sh"

export LOGDIR="${LOGDIR:-$BASE_DATA/opsd/logs}"
mkdir -p "$LOGDIR"
export WANDB_PROJECT="${WANDB_PROJECT:-opsd}"

MODEL_NAME="${MODEL_NAME:-GSAI-ML/LLaDA-8B-Instruct}"
OPSD_DOMAINS_RAW="${OPSD_DOMAINS:-countdown,sudoku,kodcode,knights_and_knaves,math,gsm8k}"
if [[ -n "${DATASET:-}" ]]; then
  OPSD_DOMAINS_RAW="$DATASET"
fi
CONTINUE_ON_ERROR="${CONTINUE_ON_ERROR:-1}"
NUM_ITER="${NUM_ITER:-12}"
OPSD_BATCH_DIVIDE="${OPSD_BATCH_DIVIDE:-$NUM_ITER}"

PER_DEVICE_TRAIN_BS="${PER_DEVICE_TRAIN_BS:-1}"
# Eval is inference-only; can exceed train batch size (override if OOM).
PER_DEVICE_EVAL_BS="${PER_DEVICE_EVAL_BS:-12}"
GRAD_ACCUM="${GRAD_ACCUM:-1}"
# Not grouped by num_generations, so set to 1
NUM_GENERATIONS="${NUM_GENERATIONS:-1}"

case "$MODEL_NAME" in
  inclusionAI/LLaDA2*|JetLM/SDAR*|Gen-Verse/TraDo*|Gen-Verse/SDAR*|Dream-org/Dream*)
    ATTN_IMPL="sdpa" ;;
  *)
    ATTN_IMPL="${ATTN_IMPL:-flash_attention_2}" ;;
esac

SAFE_MODEL_NAME=$(echo "$MODEL_NAME" | tr '/' '-')

DOMAINS=()
while IFS= read -r line || [[ -n "$line" ]]; do
  line="${line#"${line%%[![:space:]]*}"}"
  line="${line%"${line##*[![:space:]]}"}"
  [[ -n "$line" ]] && DOMAINS+=("$line")
done < <(printf '%s\n' "$OPSD_DOMAINS_RAW" | tr ',' '\n')

if [ ${#DOMAINS[@]} -eq 0 ]; then
  echo "ERROR: no domains after parsing OPSD_DOMAINS/DATASET='$OPSD_DOMAINS_RAW'"
  exit 1
fi

echo "============================================================"
echo " OPSD single-domain sweep"
echo "============================================================"
echo " Repo:              $REPO_ROOT"
echo " Model:             $MODEL_NAME"
echo " Domains (${#DOMAINS[@]}): ${DOMAINS[*]}"
echo " num_iterations:    $NUM_ITER"
echo " opsd_batch_divide: $OPSD_BATCH_DIVIDE"
echo " per_device_eval_bs: $PER_DEVICE_EVAL_BS"
echo " Continue on error: $CONTINUE_ON_ERROR"
echo "============================================================"

run_opsd_domain() {
  local domain="$1"
  local run_name="opsd_${domain}"
  local rl_run_name="${run_name}_${SAFE_MODEL_NAME}"

  echo
  echo "----------------------------------------------------------------"
  echo "OPSD single-domain run"
  echo "  domain:     $domain"
  echo "  run_name:   $run_name"
  echo "  output_dir: checkpoints/${run_name}/${SAFE_MODEL_NAME}"
  echo "  log:        $LOGDIR/${run_name}.log"
  echo "----------------------------------------------------------------"

  CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" accelerate launch \
    --config_file "rl/accelerate.yaml" \
    --num_processes "${NUM_PROCESSES:-1}" \
    --main_process_port $((RANDOM % 10000 + 20000)) rl/run_train.py \
    --config "rl/train.yaml" \
    --model_path "$MODEL_NAME" \
    --attn_implementation "$ATTN_IMPL" \
    --dataset "$domain" \
    --trainer_type opsd \
    --num_iterations "$NUM_ITER" \
    --opsd_batch_divide "$OPSD_BATCH_DIVIDE" \
    --num_generations "$NUM_GENERATIONS" \
    --per_device_train_batch_size "$PER_DEVICE_TRAIN_BS" \
    --per_device_eval_batch_size "$PER_DEVICE_EVAL_BS" \
    --gradient_accumulation_steps "$GRAD_ACCUM" \
    --run_name "$rl_run_name" \
    --wandb_project "$WANDB_PROJECT" \
    --log_completions true \
    --output_dir "checkpoints/${run_name}/${SAFE_MODEL_NAME}" \
    2>&1 | tee -a "$LOGDIR/${run_name}.log"
}

FAILED=()
for domain in "${DOMAINS[@]}"; do
  if run_opsd_domain "$domain"; then
    echo "Finished: opsd (domain=$domain)"
  else
    rc=$?
    echo "OPSD run failed for domain=$domain (exit $rc)."
    FAILED+=("domain=$domain (exit $rc)")
    if [[ "$CONTINUE_ON_ERROR" != "1" ]]; then
      echo "CONTINUE_ON_ERROR=0 — aborting."
      exit "$rc"
    fi
    echo "Continuing to next domain."
  fi
done

echo
if [ ${#FAILED[@]} -ne 0 ]; then
  echo "The following OPSD single-domain runs failed:"
  for f in "${FAILED[@]}"; do
    echo " - $f"
  done
  exit 1
fi

echo "All OPSD single-domain runs finished successfully."
