#!/bin/bash

#SBATCH --job-name=cld_stable_drl_llada2_lora
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=200G
#SBATCH --time=160:00:00
#SBATCH --partition=<YOUR_PARTITION>
#SBATCH --qos=<YOUR_QOS>
#SBATCH --gres=gpu:1
#SBATCH --account=<YOUR_ACCOUNT>
#SBATCH -o ./logs/%A.output
#SBATCH -e ./logs/%A.error

# CLD on a LLaDA2 backbone with LoRA. One invocation trains one stage of the
# domain stream; run the stages in order with the same CLD_MEMORY_PATH:
#   DATASET=knights_and_knaves CLD_STAGE_ID=round-1 bash scripts/cld/cld_stable_drl_llada2_lora.sh
#   DATASET=math               CLD_STAGE_ID=round-2 bash scripts/cld/cld_stable_drl_llada2_lora.sh
#   DATASET=kodcode            CLD_STAGE_ID=round-3 bash scripts/cld/cld_stable_drl_llada2_lora.sh
# Edit #SBATCH for your cluster. Activate conda env before running locally.

set -euo pipefail

_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../../env_common.sh
source "${_SCRIPT_DIR}/../../env_common.sh"

echo "Saving to $BASE_DATA"
export WANDB_DIR="${WANDB_DIR:-$BASE_DATA}"

export LOGDIR=$BASE_DATA/cld/logs
mkdir -p $LOGDIR

export WANDB_PROJECT="${WANDB_PROJECT:-cld_stable_drl_llada2_lora}"

# gfx950 bf16 GEMM workaround; harmless on other backends.
export ROCBLAS_USE_HIPBLASLT="${ROCBLAS_USE_HIPBLASLT:-0}"
export BLOCKR1_HELDOUT_FRACTION="${BLOCKR1_HELDOUT_FRACTION:-0.1}"

MODEL_NAME="${MODEL_NAME:-inclusionAI/LLaDA2.0-mini}"
ATTN_IMPL="${ATTN_IMPL:-sdpa}"

DATASET="${DATASET:-knights_and_knaves}"
CLD_STAGE_ID="${CLD_STAGE_ID:-$DATASET}"
INIT_ADAPTER_PATH="${INIT_ADAPTER_PATH:-}"
if [ -n "$INIT_ADAPTER_PATH" ] && [ -f "$INIT_ADAPTER_PATH/dcl_memory.json" ]; then
  CLD_MEMORY_PATH="${CLD_MEMORY_PATH:-$INIT_ADAPTER_PATH/dcl_memory.json}"
else
  CLD_MEMORY_PATH="${CLD_MEMORY_PATH:-$BASE_DATA/cld/alignment_memory_llada2.json}"
fi
mkdir -p "$(dirname "$CLD_MEMORY_PATH")"

BLOCK_LENGTH="${BLOCK_LENGTH:-32}"
LORA_R="${LORA_R:-32}"
LORA_ALPHA="${LORA_ALPHA:-64}"
LEARNING_RATE="${LEARNING_RATE:-3.0e-06}"
PER_DEVICE_TRAIN_BS="${PER_DEVICE_TRAIN_BS:-24}"
PER_DEVICE_EVAL_BS="${PER_DEVICE_EVAL_BS:-24}"
GRAD_ACCUM="${GRAD_ACCUM:-1}"
NUM_PROCESSES="${NUM_PROCESSES:-1}"

CLD_TRAJECTORY_ALPHA="${CLD_TRAJECTORY_ALPHA:-0.5}"
CLD_LAMBDA_TRAJECTORY="${CLD_LAMBDA_TRAJECTORY:-1.0}"
CLD_MEMORY_PER_DOMAIN="${CLD_MEMORY_PER_DOMAIN:-100}"
CLD_MEMORY_BATCH_SIZE="${CLD_MEMORY_BATCH_SIZE:-4}"
CLD_STATES_PER_UPDATE="${CLD_STATES_PER_UPDATE:-8}"
CLD_TEACHER_TOP_K="${CLD_TEACHER_TOP_K:-32}"
CLD_RANKING_TEMPERATURE="${CLD_RANKING_TEMPERATURE:-0.1}"

RUN_NAME="${RUN_NAME:-cld_stable_drl_llada2_lora}"
SAFE_MODEL_NAME=$(echo "$MODEL_NAME" | tr / -)
RL_RUN_NAME=${RUN_NAME}_${CLD_STAGE_ID}_${SAFE_MODEL_NAME}

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" accelerate launch \
  --config_file "rl/accelerate.yaml" \
  --num_processes "$NUM_PROCESSES" \
  --main_process_port $((RANDOM % 10000 + 20000)) rl/run_train.py \
  --config "rl/train.yaml" \
  --model_path "$MODEL_NAME" \
  --attn_implementation "$ATTN_IMPL" \
  --dataset "$DATASET" \
  --trainer_type stable_drl \
  --use_peft true \
  --lora_r "$LORA_R" \
  --lora_alpha "$LORA_ALPHA" \
  --learning_rate "$LEARNING_RATE" \
  --block_length "$BLOCK_LENGTH" \
  --use_cld true \
  --cld_stage_id "$CLD_STAGE_ID" \
  --cld_memory_path "$CLD_MEMORY_PATH" \
  ${INIT_ADAPTER_PATH:+--init_adapter_path "$INIT_ADAPTER_PATH"} \
  --cld_trajectory_alpha "$CLD_TRAJECTORY_ALPHA" \
  --cld_lambda_trajectory "$CLD_LAMBDA_TRAJECTORY" \
  --cld_memory_per_domain "$CLD_MEMORY_PER_DOMAIN" \
  --cld_memory_batch_size "$CLD_MEMORY_BATCH_SIZE" \
  --cld_states_per_update "$CLD_STATES_PER_UPDATE" \
  --cld_teacher_top_k "$CLD_TEACHER_TOP_K" \
  --cld_ranking_temperature "$CLD_RANKING_TEMPERATURE" \
  --cld_trajectory_states_per_block 1 \
  --cld_gradient_checkpointing true \
  --per_device_train_batch_size "$PER_DEVICE_TRAIN_BS" \
  --per_device_eval_batch_size "$PER_DEVICE_EVAL_BS" \
  --gradient_accumulation_steps "$GRAD_ACCUM" \
  --run_name "$RL_RUN_NAME" \
  --wandb_project "$WANDB_PROJECT" \
  --output_dir "checkpoints/${RUN_NAME}/${CLD_STAGE_ID}/${SAFE_MODEL_NAME}" \
  2>&1 | tee -a "$LOGDIR/$RL_RUN_NAME.log"
