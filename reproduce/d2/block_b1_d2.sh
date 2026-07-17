#!/bin/bash
# Block-R1 + b1 prompt format (\\block) + D1 (d2-StepMerge / clipped GRPO).
# Note: b1_d2 uses dynamic_generate to truncate blocks by \\block.

#SBATCH --job-name=block_b1_d2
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
export HF_DATASETS_CACHE=$BASE_DATA/cache_hugg
export HF_HOME=$BASE_DATA/cache_hugg
export HF_HUB_CACHE=$BASE_DATA/cache_hugg
export WANDB_DIR=$BASE_DATA
export LOGDIR=$BASE_DATA/r1_diff/logs
mkdir -p "$LOGDIR"

export WANDB_PROJECT=block_b1_d2
# export WANDB_MODE=offline

MODEL_NAME="${MODEL_NAME:-GSAI-ML/LLaDA-8B-Instruct}"
BLOCK_R1_TRAIN_JSONL="${BLOCK_R1_TRAIN_JSONL:-${REPO_ROOT}/dataset/multi/block_r1_A_gt_B_multi_train/train.jsonl}"
R1_DOMAINS="${R1_DOMAINS:-gsm8k,math,countdown,sudoku,kodcode,knights_and_knaves}"

RUN_NAME=block_b1_d2_multi
NUM_ITER=12
SAFE_MODEL_NAME=$(echo "$MODEL_NAME" | tr '/' '-')
RL_RUN_NAME=${RUN_NAME}_${SAFE_MODEL_NAME}

CUDA_VISIBLE_DEVICES=0,1,2,3 accelerate launch \
    --config_file "rl/accelerate.yaml" \
    --num_processes 4 \
    --main_process_port $((RANDOM % 10000 + 20000)) rl/run_block_r1.py \
    --config "rl/train.yaml" \
    --model_path "$MODEL_NAME" \
    --num_iterations "$NUM_ITER" \
    --dataset gsm8k \
    --trainer_type block_r1_b1_d2 \
    --d2_N "${D2_N:-8}" \
    --gradient_accumulation_steps "${GRAD_ACCUM:-16}" \
    --use_r1 true \
    --use_block_r1_dataset true \
    --block_r1_train_jsonl "$BLOCK_R1_TRAIN_JSONL" \
    --r1_domains "$R1_DOMAINS" \
    --run_name "$RL_RUN_NAME" \
    --wandb_project "$WANDB_PROJECT" \
    --log_completions true \
    --output_dir "checkpoints/${RUN_NAME}/${SAFE_MODEL_NAME}" \
    2>&1 | tee -a "$LOGDIR/$RUN_NAME.log"
