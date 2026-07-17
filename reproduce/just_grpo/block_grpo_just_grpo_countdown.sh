#!/bin/bash
# Convenience wrapper: Block-GRPO + JustGRPO, single-domain countdown.
_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../../env_common.sh
source "${_SCRIPT_DIR}/../../env_common.sh"

export DATASET="countdown"
export BLOCK_GRPO_SINGLE_DOMAIN="countdown"
export BLOCK_GRPO_EVAL_DOMAINS="countdown"
exec "$(dirname "${BASH_SOURCE[0]}")/block_grpo_just_grpo.sh"

