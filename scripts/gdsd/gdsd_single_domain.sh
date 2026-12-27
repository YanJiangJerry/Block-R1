#!/bin/bash
# GDSD single-domain sweep.
#
# Usage (from repo root):
#   bash run/gdsd/gdsd_single_domain.sh
#   GDSD_DOMAINS=gsm8k,math bash run/gdsd/gdsd_single_domain.sh
#   DATASET=gsm8k bash run/gdsd/gdsd_single_domain.sh

set -euo pipefail

_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${_SCRIPT_DIR}/../.." && pwd)"
cd "$REPO_ROOT"

# shellcheck source=../../env_common.sh
source "${_SCRIPT_DIR}/../../env_common.sh"

export LOGDIR="${LOGDIR:-$BASE_DATA/gdsd/logs}"
mkdir -p "$LOGDIR"
export WANDB_PROJECT="${WANDB_PROJECT:-gdsd}"

MODEL_NAME="${MODEL_NAME:-GSAI-ML/LLaDA-8B-Instruct}"
GDSD_DOMAINS_RAW="${GDSD_DOMAINS:-countdown,sudoku,kodcode,knights_and_knaves,math,gsm8k}"
if [[ -n "${DATASET:-}" ]]; then
  GDSD_DOMAINS_RAW="$DATASET"
fi
CONTINUE_ON_ERROR="${CONTINUE_ON_ERROR:-1}"

NUM_ITER="${NUM_ITER:-8}"
NUM_MC="${NUM_MC:-2}"
PSI="${PSI:-10.0}"
EPSILON="${EPSILON:-0.0004}"
BETA_KL="${BETA_KL:-0.001}"
DIFFUSION_STEPS="${DIFFUSION_STEPS:-256}"
TEMPERATURE="${TEMPERATURE:-1.0}"
PER_DEVICE_TRAIN_BS="${PER_DEVICE_TRAIN_BS:-6}"
PER_DEVICE_EVAL_BS="${PER_DEVICE_EVAL_BS:-6}"
GRAD_ACCUM="${GRAD_ACCUM:-2}"
NUM_GENERATIONS="${NUM_GENERATIONS:-6}"
MAX_COMPLETION_LENGTH="${MAX_COMPLETION_LENGTH:-256}"
MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-400}"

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
done < <(printf '%s\n' "$GDSD_DOMAINS_RAW" | tr ',' '\n')

if [ ${#DOMAINS[@]} -eq 0 ]; then
  echo "ERROR: no domains after parsing GDSD_DOMAINS/DATASET='$GDSD_DOMAINS_RAW'"
  exit 1
fi

echo "============================================================"
echo " GDSD single-domain sweep"
echo "============================================================"
echo " Repo:              $REPO_ROOT"
echo " Model:             $MODEL_NAME"
echo " Domains (${#DOMAINS[@]}): ${DOMAINS[*]}"
echo " psi / num_mc:      $PSI / $NUM_MC"
echo " epsilon / beta:    $EPSILON / $BETA_KL"
echo " num_iterations:    $NUM_ITER"
echo " Continue on error: $CONTINUE_ON_ERROR"
echo "============================================================"

run_gdsd_domain() {
  local domain="$1"
  local run_name="gdsd_${domain}"
  local rl_run_name="${run_name}_${SAFE_MODEL_NAME}"

  echo
  echo "----------------------------------------------------------------"
  echo "GDSD single-domain run"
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
    --trainer_type gdsd \
    --gdsd_psi "$PSI" \
    --gdsd_num_mc "$NUM_MC" \
    --gdsd_use_tlc true \
    --gdsd_leave_one_out true \
    --scale_rewards false \
    --epsilon "$EPSILON" \
    --beta "$BETA_KL" \
    --temperature "$TEMPERATURE" \
    --diffusion_steps "$DIFFUSION_STEPS" \
    --max_completion_length "$MAX_COMPLETION_LENGTH" \
    --max_prompt_length "$MAX_PROMPT_LENGTH" \
    --num_iterations "$NUM_ITER" \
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
  if run_gdsd_domain "$domain"; then
    echo "Finished: gdsd (domain=$domain)"
  else
    rc=$?
    echo "GDSD run failed for domain=$domain (exit $rc)."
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
  echo "The following GDSD single-domain runs failed:"
  for f in "${FAILED[@]}"; do
    echo " - $f"
  done
  exit 1
fi

echo "All GDSD single-domain runs finished successfully."
