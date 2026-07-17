#!/bin/bash
# R1 + (b1) GDPO multi-domain.

#SBATCH --job-name=r1_b1_gdpo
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

# Optional modules (cluster-specific). Do not fail if missing.
_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../../env_common.sh
source "${_SCRIPT_DIR}/../../env_common.sh"

module --ignore_cache load gcc/12.3.0 2>/dev/null || true
module --ignore_cache load cuda/12.2.0 2>/dev/null || true

export BASE_DATA="${BASE_DATA:-data}"
export VAR_DATA=$BASE_DATA/r1_b1_diff
export HF_DATASETS_CACHE=$BASE_DATA/cache_hugg
export HF_HOME=$BASE_DATA/cache_hugg
export HF_HUB_CACHE=$BASE_DATA/cache_hugg
export WANDB_DIR=$BASE_DATA
export LOGDIR=$BASE_DATA/r1_b1_diff/logs
mkdir -p $LOGDIR
export WANDB_PROJECT=r1_b1_gdpo
export WANDB_MODE=offline
export WANDB_DISABLED=false

MODEL_NAME=GSAI-ML/LLaDA-8B-Instruct

R1_DOMAINS="gsm8k,math,countdown,sudoku,kodcode,knights_and_knaves"
R1_BLOCK_SIZE_CANDIDATES="4,8,16,32,64,128"

RUN_NAME=r1_b1_gdpo_multi_domain
NUM_ITER=12
SAFE_MODEL_NAME=$(echo "$MODEL_NAME" | tr '/' '-')
RL_RUN_NAME=${RUN_NAME}_${SAFE_MODEL_NAME}

{
CUDA_VISIBLE_DEVICES=0,1,2,3 accelerate launch \
    --config_file "rl/accelerate.yaml" \
    --num_processes 4 \
    --main_process_port $((RANDOM % 10000 + 20000)) rl/run_multi_train.py \
    --config "rl/train.yaml" \
    --model_path "$MODEL_NAME" \
    --num_iterations "$NUM_ITER" \
    --dataset gsm8k \
    --trainer_type r1_b1_gdpo \
    --use_r1 true \
    --r1_domains "$R1_DOMAINS" \
    --r1_block_size_candidates "$R1_BLOCK_SIZE_CANDIDATES" \
    --run_name "$RL_RUN_NAME" \
    --wandb_project "$WANDB_PROJECT" \
    --log_completions true \
    --output_dir "checkpoints/${RUN_NAME}/${SAFE_MODEL_NAME}"
} 2>&1 | tee -a "${LOGDIR}/${RUN_NAME}.log"

