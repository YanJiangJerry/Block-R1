# =============================================================================
# env_common.sh — shared environment for Block-R1 start_*.sh / run/*.sh scripts
# =============================================================================
# Usage:
#   _SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
#   source "${_SCRIPT_DIR}/../../env_common.sh"   # from reproduce/<subdir>/
#   source "${SCRIPT_DIR}/env_common.sh"          # from repo root
#
# Sets: REPO_ROOT, PYTHONPATH, BASE_DATA, HF_* cache vars.
# SLURM: scripts use #SBATCH --account=<YOUR_ACCOUNT> (override with sbatch --account=...).
# HF: if repo has data/cache_hugg it is used; else ~/.cache/huggingface.
# Set HF_HUB_OFFLINE=1 (and populate cache) on air-gapped clusters.
# =============================================================================

if [[ -n "${_DLLM_RL_ENV_COMMON_SOURCED:-}" ]]; then
  return 0 2>/dev/null || exit 0
fi
_DLLM_RL_ENV_COMMON_SOURCED=1

_DLLM_RL_ENV_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$_DLLM_RL_ENV_DIR}"
cd "$REPO_ROOT"

if command -v module >/dev/null 2>&1; then
  module --ignore_cache load gcc/12.3.0 2>/dev/null || true
fi

# rl/run_train.py mixes flat imports (data_utils) and package imports (rl.trainers.*).
export PYTHONPATH="${REPO_ROOT}/rl:${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export BASE_DATA="${BASE_DATA:-data}"

# Activate Python env: DLLM_RL_VENV > repo .venv > conda env dllm-rl.
if [[ -z "${VIRTUAL_ENV:-}" && -z "${CONDA_DEFAULT_ENV:-}" ]]; then
  if [[ -n "${DLLM_RL_VENV:-}" && -f "${DLLM_RL_VENV}/bin/activate" ]]; then
    # shellcheck source=/dev/null
    source "${DLLM_RL_VENV}/bin/activate"
  elif [[ -f "${REPO_ROOT}/.venv/bin/activate" ]]; then
    # shellcheck source=/dev/null
    source "${REPO_ROOT}/.venv/bin/activate"
  elif [[ -f "${HOME}/miniconda3/etc/profile.d/conda.sh" ]]; then
    # shellcheck source=/dev/null
    source "${HOME}/miniconda3/etc/profile.d/conda.sh"
    conda activate "${DLLM_RL_CONDA_ENV:-dllm-rl}" 2>/dev/null || true
  fi
fi

# module load gcc may prepend system Python; keep project env first on PATH.
if [[ -n "${CONDA_PREFIX:-}" ]]; then
  export PATH="${CONDA_PREFIX}/bin:${PATH}"
elif [[ -n "${VIRTUAL_ENV:-}" ]]; then
  export PATH="${VIRTUAL_ENV}/bin:${PATH}"
fi

# Runtime dirs (gitignored on a fresh clone).
mkdir -p \
  "${REPO_ROOT}/${BASE_DATA}/cache_hugg" \
  "${REPO_ROOT}/${BASE_DATA}/wandb" \
  "${REPO_ROOT}/${BASE_DATA}/block_grpo/logs" \
  "${REPO_ROOT}/logs" \
  "${REPO_ROOT}/checkpoints" \
  "${REPO_ROOT}/results" 2>/dev/null || true

if [ -d "${REPO_ROOT}/data/cache_hugg" ]; then
  _DEFAULT_HF_CACHE="${REPO_ROOT}/data/cache_hugg"
else
  _DEFAULT_HF_CACHE="${HOME}/.cache/huggingface"
fi
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$_DEFAULT_HF_CACHE}"
export HF_HOME="${HF_HOME:-$_DEFAULT_HF_CACHE}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$_DEFAULT_HF_CACHE}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-0}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-0}"

unset _DEFAULT_HF_CACHE _DLLM_RL_ENV_DIR
