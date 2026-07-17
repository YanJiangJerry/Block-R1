#!/bin/bash
set -o pipefail
# Block-R1: multi-domain offline JSONL + JustGRPO (per-sample br1_best_block_size).
# Prereq: build train.jsonl via start_block_r1.sh (or equivalent build_block_r1).

#SBATCH --job-name=block_r1_just_grpo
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

_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../../env_common.sh
source "${_SCRIPT_DIR}/../../env_common.sh"

module --ignore_cache load gcc/12.3.0
module --ignore_cache load cuda/12.2.0

export BASE_DATA="${BASE_DATA:-data}"
export VAR_DATA="${VAR_DATA:-$BASE_DATA/r1_diff}"
export HF_DATASETS_CACHE=$BASE_DATA/cache_hugg
export HF_HOME=$BASE_DATA/cache_hugg
export HF_HUB_CACHE=$BASE_DATA/cache_hugg
export WANDB_DIR=$BASE_DATA
export LOGDIR="${LOGDIR:-$BASE_DATA/r1_diff/logs}"
mkdir -p "$LOGDIR"
export WANDB_PROJECT="${WANDB_PROJECT:-block_r1_just_grpo}"

# MODEL_NAME=GSAI-ML/LLaDA-8B-Instruct
# MODEL_NAME=Dream-org/Dream-v0-Instruct-7B
MODEL_NAME="${MODEL_NAME:-GSAI-ML/LLaDA-8B-Instruct}"

case "$MODEL_NAME" in
  inclusionAI/LLaDA2*|JetLM/SDAR*|Gen-Verse/TraDo*|Gen-Verse/SDAR*|Dream-org/Dream*)
    ATTN_IMPL="sdpa" ;;
  *)
    ATTN_IMPL="flash_attention_2" ;;
esac

BLOCK_R1_TRAIN_JSONL="${BLOCK_R1_TRAIN_JSONL:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/dataset/multi/block_r1_A_gt_B_multi_train/train.jsonl}"
R1_DOMAINS="${R1_DOMAINS:-gsm8k,math,countdown,sudoku,kodcode,knights_and_knaves}"

RUN_NAME=block_r1_just_grpo_multi
NUM_ITER="${NUM_ITER:-12}"
SAFE_MODEL_NAME=$(echo "$MODEL_NAME" | tr '/' '-')
RL_RUN_NAME=${RUN_NAME}_${SAFE_MODEL_NAME}

cd "$(dirname "${BASH_SOURCE[0]}")/../.." || exit 1

export PYTORCH_HIP_ALLOC_CONF="${PYTORCH_HIP_ALLOC_CONF:-expandable_segments:True}"
if [ "${NUM_PROCESSES:-4}" = "1" ]; then
    PER_DEVICE_TRAIN_BS="${PER_DEVICE_TRAIN_BS:-2}"
    PER_DEVICE_EVAL_BS="${PER_DEVICE_EVAL_BS:-2}"
    NUM_GENERATIONS="${NUM_GENERATIONS:-2}"
    GRAD_ACCUM="${GRAD_ACCUM:-8}"
    MAX_COMPLETION_LENGTH="${MAX_COMPLETION_LENGTH:-64}"
    DIFFUSION_STEPS="${DIFFUSION_STEPS:-32}"
    GENERATION_BATCH_SIZE="${GENERATION_BATCH_SIZE:-1}"
else
    PER_DEVICE_TRAIN_BS="${PER_DEVICE_TRAIN_BS:-12}"
    PER_DEVICE_EVAL_BS="${PER_DEVICE_EVAL_BS:-12}"
    NUM_GENERATIONS="${NUM_GENERATIONS:-6}"
    GRAD_ACCUM="${GRAD_ACCUM:-1}"
    MAX_COMPLETION_LENGTH="${MAX_COMPLETION_LENGTH:-256}"
    DIFFUSION_STEPS="${DIFFUSION_STEPS:-128}"
    GENERATION_BATCH_SIZE="${GENERATION_BATCH_SIZE:-6}"
fi

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}" accelerate launch \
    --config_file "rl/accelerate.yaml" \
    --num_processes "${NUM_PROCESSES:-4}" \
    --main_process_port $((RANDOM % 10000 + 20000)) rl/run_block_r1.py \
    --config "rl/train.yaml" \
    --model_path "$MODEL_NAME" \
    --num_iterations "$NUM_ITER" \
    --dataset gsm8k \
    --trainer_type block_r1_just_grpo \
    --use_r1 true \
    --use_block_r1_dataset true \
    --block_r1_train_jsonl "$BLOCK_R1_TRAIN_JSONL" \
    --r1_domains "$R1_DOMAINS" \
    --run_name "$RL_RUN_NAME" \
    --wandb_project "$WANDB_PROJECT" \
    --log_completions "${LOG_COMPLETIONS:-true}" \
    --output_dir "checkpoints/${RUN_NAME}/${SAFE_MODEL_NAME}" \
    --attn_implementation "$ATTN_IMPL" \
    --beta 0 \
    --sync_ref_model false \
    --random_masking false \
    --per_device_train_batch_size "$PER_DEVICE_TRAIN_BS" \
    --per_device_eval_batch_size "$PER_DEVICE_EVAL_BS" \
    --num_generations "$NUM_GENERATIONS" \
    --gradient_accumulation_steps "$GRAD_ACCUM" \
    --max_completion_length "$MAX_COMPLETION_LENGTH" \
    --diffusion_steps "$DIFFUSION_STEPS" \
    --generation_batch_size "$GENERATION_BATCH_SIZE" \
    --just_grpo_rollout_block_length "${JUST_GRPO_ROLLOUT_BLOCK_LENGTH:-1}" \
    2>&1 | tee -a "$LOGDIR/$RUN_NAME.log"
