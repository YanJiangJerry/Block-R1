#!/bin/bash
ulimit -c 0

SCRIPTS=(
    # ============================================
    # d1 scripts (Diffusion-GRPO baseline)
    # ============================================
    "scripts/grpo/grpo_countdown.sh"
    "scripts/grpo/grpo_sudoku.sh"
    "scripts/grpo/grpo_math.sh"
    "scripts/grpo/grpo_gsm8k.sh"
    "scripts/grpo/grpo_kodcode.sh"
    "scripts/grpo/grpo_knights_and_knaves.sh"
    "scripts/grpo/grpo_humaneval.sh"
    "scripts/grpo/grpo_mbpp.sh"

    # ============================================
    # b1_d1 scripts (Block-based d1)
    # ============================================
    "scripts/d1/b1_d1_countdown.sh"
    "scripts/d1/b1_d1_sudoku.sh"
    "scripts/d1/b1_d1_math.sh"
    "scripts/d1/b1_d1_gsm8k.sh"
    "scripts/d1/b1_d1_kodcode.sh"
    "scripts/d1/b1_d1_knights_and_knaves.sh"
    "scripts/d1/b1_d1_humaneval.sh"
    "scripts/d1/b1_d1_mbpp.sh"

    # ============================================
    # d1_SFT scripts (d1 with SFT initialization)
    # ============================================
    "scripts/d1/d1_SFT_countdown.sh"
    "scripts/d1/d1_SFT_sudoku.sh"
    "scripts/d1/d1_SFT_math.sh"
    "scripts/d1/d1_SFT_gsm8k.sh"
    "scripts/d1/d1_SFT_kodcode.sh"
    "scripts/d1/d1_SFT_knights_and_knaves.sh"
    "scripts/d1/d1_SFT_humaneval.sh"
    "scripts/d1/d1_SFT_mbpp.sh"

    # ============================================
    # wd1 scripts (WD1 method)
    # ============================================
    "scripts/wd1/wd1_countdown.sh"
    "scripts/wd1/wd1_sudoku.sh"
    "scripts/wd1/wd1_math.sh"
    "scripts/wd1/wd1_gsm8k.sh"
    "scripts/wd1/wd1_kodcode.sh"
    "scripts/wd1/wd1_knights_and_knaves.sh"
    "scripts/wd1/wd1_humaneval.sh"
    "scripts/wd1/wd1_mbpp.sh"

    # ============================================
    # b1_wd1 scripts (Block-based WD1)
    # ============================================
    "scripts/wd1/b1_wd1_countdown.sh"
    "scripts/wd1/b1_wd1_sudoku.sh"
    "scripts/wd1/b1_wd1_math.sh"
    "scripts/wd1/b1_wd1_gsm8k.sh"
    "scripts/wd1/b1_wd1_kodcode.sh"
    "scripts/wd1/b1_wd1_knights_and_knaves.sh"
    "scripts/wd1/b1_wd1_humaneval.sh"
    "scripts/wd1/b1_wd1_mbpp.sh"

    # ============================================
    # gdpo scripts (GDPO baseline)
    # ============================================
    "scripts/gdpo/gdpo_countdown.sh"
    "scripts/gdpo/gdpo_sudoku.sh"
    "scripts/gdpo/gdpo_math.sh"
    "scripts/gdpo/gdpo_gsm8k.sh"
    "scripts/gdpo/gdpo_kodcode.sh"
    "scripts/gdpo/gdpo_knights_and_knaves.sh"
    "scripts/gdpo/gdpo_humaneval.sh"
    "scripts/gdpo/gdpo_mbpp.sh"

    # ============================================
    # b1_gdpo scripts (Block-based GDPO)
    # ============================================
    "scripts/gdpo/b1_gdpo_countdown.sh"
    "scripts/gdpo/b1_gdpo_sudoku.sh"
    "scripts/gdpo/b1_gdpo_math.sh"
    "scripts/gdpo/b1_gdpo_gsm8k.sh"
    "scripts/gdpo/b1_gdpo_kodcode.sh"
    "scripts/gdpo/b1_gdpo_knights_and_knaves.sh"
    "scripts/gdpo/b1_gdpo_humaneval.sh"
    "scripts/gdpo/b1_gdpo_mbpp.sh"

    # ============================================
    # mdpo scripts (MDPO baseline)
    # ============================================
    "scripts/mdpo/mdpo_countdown.sh"
    "scripts/mdpo/mdpo_sudoku.sh"
    "scripts/mdpo/mdpo_math.sh"
    "scripts/mdpo/mdpo_gsm8k.sh"
    "scripts/mdpo/mdpo_kodcode.sh"
    "scripts/mdpo/mdpo_knights_and_knaves.sh"
    "scripts/mdpo/mdpo_humaneval.sh"
    "scripts/mdpo/mdpo_mbpp.sh"

    # ============================================
    # b1_mdpo scripts (Block-based MDPO)
    # ============================================
    "scripts/mdpo/b1_mdpo_countdown.sh"
    "scripts/mdpo/b1_mdpo_sudoku.sh"
    "scripts/mdpo/b1_mdpo_math.sh"
    "scripts/mdpo/b1_mdpo_gsm8k.sh"
    "scripts/mdpo/b1_mdpo_kodcode.sh"
    "scripts/mdpo/b1_mdpo_knights_and_knaves.sh"
    "scripts/mdpo/b1_mdpo_humaneval.sh"
    "scripts/mdpo/b1_mdpo_mbpp.sh"

    # ============================================
    # stable_drl scripts (StableDRL method)
    # ============================================
    "scripts/stable_drl/stable_drl_countdown.sh"
    "scripts/stable_drl/stable_drl_sudoku.sh"
    "scripts/stable_drl/stable_drl_math.sh"
    "scripts/stable_drl/stable_drl_gsm8k.sh"
    "scripts/stable_drl/stable_drl_kodcode.sh"
    "scripts/stable_drl/stable_drl_knights_and_knaves.sh"
    "scripts/stable_drl/stable_drl_humaneval.sh"
    "scripts/stable_drl/stable_drl_mbpp.sh"

    # ============================================
    # espo scripts (ESPO method)
    # ============================================
    "scripts/espo/espo_countdown.sh"
    "scripts/espo/espo_sudoku.sh"
    "scripts/espo/espo_math.sh"
    "scripts/espo/espo_gsm8k.sh"
    "scripts/espo/espo_kodcode.sh"
    "scripts/espo/espo_knights_and_knaves.sh"
    "scripts/espo/espo_humaneval.sh"
    "scripts/espo/espo_mbpp.sh"
)

# ==========================================
# GSAI-ML / LLaDA Family (v1 - 8B)
# ==========================================
# The classic 8B diffusion models
# MODEL_NAME=GSAI-ML/LLaDA-8B-Base
# MODEL_NAME=GSAI-ML/LLaDA-8B-Instruct

# ==========================================
# GSAI-ML / LLaDA 1.5
# ==========================================
# Improved alignment version using VRPO
# MODEL_NAME=GSAI-ML/LLaDA-1.5

# ==========================================
# InclusionAI / LLaDA 2 Mini Series
# ==========================================
# Lightweight implementations of LLaDA 2 architecture
# Set HF_HUB_OFFLINE and TRANSFORMERS_OFFLINE to 1 to run offline
# export HF_HUB_OFFLINE=1
# export TRANSFORMERS_OFFLINE=1
# MODEL_NAME=inclusionAI/LLaDA2.0-mini
# MODEL_NAME=inclusionAI/LLaDA2.1-mini

# ==========================================
# Dream-org / Dream Family (v0 - 7B)
# ==========================================
# Standard Text Generation
# MODEL_NAME=Dream-org/Dream-v0-Base-7B
# MODEL_NAME=Dream-org/Dream-v0-Instruct-7B

# ==========================================
# JetLM / SDAR Family (v0 - 8B)
# ==========================================
# Adapting AR model to dLLM models like Dream
# MODEL_NAME=JetLM/SDAR-8B-Chat-b32
# MODEL_NAME=Gen-Verse/TraDo-8B-Instruct
# MODEL_NAME=Gen-Verse/TraDo-8B-Thinking

# If input arguments are provided, 
# Override the default scripts list
if [ "$#" -gt 0 ]; then
    SCRIPTS=("$@")
fi

FAILED=()
for s in "${SCRIPTS[@]}"; do
    echo
    echo "----------------------------------------------------------------"
    echo "Running: $s"
    if [ ! -f "$s" ]; then
    echo "ERROR: script not found: $s"
    FAILED+=("$s (not found)")
    continue
    fi

    chmod +x "$s" 2>/dev/null || true

    if bash "$s"; then
    echo "Finished: $s"
    else
    rc=$?
    echo "Script $s exited with code $rc. Continuing to next script."
    FAILED+=("$s (exit $rc)")
    fi
done

echo
if [ ${#FAILED[@]} -ne 0 ]; then
    echo "The following scripts failed or were missing:"
    for f in "${FAILED[@]}"; do
    echo " - $f"
    done
    echo "Completed with errors. See above list."
    exit 1
else
    echo "All scripts finished successfully."
fi