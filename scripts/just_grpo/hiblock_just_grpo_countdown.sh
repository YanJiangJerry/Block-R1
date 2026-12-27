#!/bin/bash
# Convenience wrapper: HiBlock + JustGRPO, single-domain countdown.
_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../../env_common.sh
source "${_SCRIPT_DIR}/../../env_common.sh"

export DATASET="countdown"
export HIBLOCK_SINGLE_DOMAIN="countdown"
export HIBLOCK_EVAL_DOMAINS="countdown"
exec "$(dirname "${BASH_SOURCE[0]}")/hiblock_just_grpo.sh"

