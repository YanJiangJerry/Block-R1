#!/bin/bash
# JustGRPO + b1 prompts (\block). Same algorithm as just_grpo; only prompt format switches to b1.

#SBATCH --job-name=b1_just_grpo
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=200G
#SBATCH --time=48:00:00
#SBATCH --partition=<YOUR_PARTITION>
#SBATCH --qos=<YOUR_QOS>
#SBATCH --gres=gpu:4
#SBATCH --account=<YOUR_ACCOUNT>
#SBATCH -o ./logs/%A.output
#SBATCH -e ./logs/%A.error

_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../../env_common.sh
source "${_SCRIPT_DIR}/../../env_common.sh"

export BASE_DATA="${BASE_DATA:-data}"
export VAR_DATA="${VAR_DATA:-$BASE_DATA/b1_just_grpo}"
export HF_DATASETS_CACHE=$BASE_DATA/cache_hugg
export HF_HOME=$BASE_DATA/cache_hugg
export HF_HUB_CACHE=$BASE_DATA/cache_hugg
export WANDB_DIR=$BASE_DATA
export LOGDIR="${LOGDIR:-$BASE_DATA/b1_just_grpo/logs}"
mkdir -p "$LOGDIR"
export WANDB_PROJECT="${WANDB_PROJECT:-b1_just_grpo}"

# MODEL_NAME=inclusionAI/LLaDA2.0-mini
MODEL_NAME="${MODEL_NAME:-GSAI-ML/LLaDA-8B-Instruct}"

case "$MODEL_NAME" in
  inclusionAI/LLaDA2*|JetLM/SDAR*|Gen-Verse/TraDo*|Gen-Verse/SDAR*|Dream-org/Dream*)
    ATTN_IMPL="sdpa" ;;
  *)
    ATTN_IMPL="flash_attention_2" ;;
esac

DATASET="sudoku"
RUN_NAME=b1_just_grpo_${DATASET}
NUM_ITER="${NUM_ITER:-8}"
SAFE_MODEL_NAME=$(echo "$MODEL_NAME" | tr '/' '-')
RL_RUN_NAME=${RUN_NAME}_${SAFE_MODEL_NAME}

cd "$(dirname "${BASH_SOURCE[0]}")/../.." || exit 1

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}" accelerate launch \
    --config_file "rl/accelerate.yaml" \
    --num_processes "${NUM_PROCESSES:-4}" \
    --main_process_port $((RANDOM % 10000 + 20000)) rl/run_train.py \
    --config "rl/train.yaml" \
    --model_path "$MODEL_NAME" \
    --num_iterations "$NUM_ITER" \
    --dataset "$DATASET" \
    --trainer_type b1_just_grpo \
    --run_name "$RL_RUN_NAME" \
    --wandb_project "$WANDB_PROJECT" \
    --output_dir "checkpoints/${RUN_NAME}/${SAFE_MODEL_NAME}" \
    --attn_implementation "$ATTN_IMPL" \
    --beta 0 \
    --sync_ref_model false \
    --random_masking false \
    --just_grpo_rollout_block_length "${JUST_GRPO_ROLLOUT_BLOCK_LENGTH:-1}" \
    2>&1 | tee -a "$LOGDIR/$RUN_NAME.log"
