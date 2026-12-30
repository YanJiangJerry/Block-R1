<div align="center">

<img src="Logo.png" alt="Block-R1" width="900"/>

[![Paper-b1](https://img.shields.io/badge/Paper-b1-red)](https://arxiv.org/abs/2605.02263)
[![Paper-Block--R1](https://img.shields.io/badge/Paper-Block--R1-red)](https://arxiv.org/abs/2605.11726)
[![Dataset](https://img.shields.io/static/v1?label=Dataset&message=Hugging%E2%80%8BFace&color=yellow)](https://huggingface.co/datasets/YanJiangJerry/Block-R1)
[![Models](https://img.shields.io/static/v1?label=Models&message=Hugging%E2%80%8BFace&color=yellow)](https://huggingface.co/YanJiangJerry/Block-R1-ckpts)
[![Code](https://img.shields.io/badge/Code-GitHub-blue)](https://github.com/YanJiangJerry/Block-R1)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

</div>


## Overview

**Block-R1** is a benchmark for **multi-domain reinforcement learning with block-based diffusion large language models**, designed to enhance block-based reasoning generation in dLLMs.

Block-R1 standardises RL training recipes, Block-R1 dataset construction, and evaluation across **reasoning, code, puzzles, and knowledge** domains, where different domains may prefer different block sizes for semi-autoregressive decoding in dLLMs.

Main components:

- **Multi-domain RL**: Train and compare the latest RL for dLLM algorithms on multiple domains and metrics under one benchmark protocol.
- **Benchmark coverage**: Diverse domains covering code, maths, puzzles, general knowledge, and advanced reasoning.
- **Block-R1 dataset construction**: Build block-based training data by comparing a student and a teacher dLLM across different block sizes.
- **Dynamic block size generation**: Support **b1** and **HiBlock**, dynamic-size reasoning block methods for dLLMs.
- **RL methods for dLLMs**: Reproduce multiple RL algorithm families under a unified codebase and consistent evaluation (including JustGRPO and CLD).
- **Self-distillation methods for dLLMs**: Support D-OPSD and GDSD (trajectory / score distillation, distinct from RL).
- **Backbone dLLMs**: Support LLaDA, LLaDA 1.5, LLaDA2 mini, Dream, SDAR, and TraDo.
- **Cross-vendor GPUs**: Support both NVIDIA CUDA and AMD ROCm environments.


## Catalogue

- [Overview](#overview)
- [Key Features](#key-features)
- [Installation and Setup](#installation-and-setup)
- [Quick Start](#quick-start)
- [Repository Structure](#repository-structure)
- [Supported dLLM Models](#supported-dllm-models)
- [Supported Methods](#supported-methods)
- [Benchmark Domains and Data](#benchmark-domains-and-data)
- [Block-R1 Dataset](#block-r1-dataset)
- [Pipeline](#pipeline)
- [SFT](#sft)
- [Performance](#performance)
- [References and Related Resources](#references-and-related-resources)


## Key Features

- **Multi-domain RL benchmark**
  - Train and compare RL algorithms on multiple domains and metrics under one benchmark protocol.
- **Block-based dataset construction**
  - Build block-based training data by comparing model A and model B across different block sizes.
- **Dynamic-size reasoning blocks**
  - Support **b1** and **HiBlock**, dynamic block size generation methods for diffusion large language models.
- **Reproducible training recipes**
  - Reproduce RL methods (d1, GRPO, WD1, GDPO, MDPO, StableDRL, ESPO, JustGRPO, d2) and most recent self-distillation methods (D-OPSD, GDSD) under `scripts/`.
- **Block-size scheduling**
  - Support **b1**, **HiBlock**, online **R1**, and offline **Block-R1** block-size recipes.
  - Support **CLD** continual learning over a domain stream (`scripts/cld/`).
- **Cross-vendor GPU support**
  - Support both NVIDIA CUDA and AMD ROCm environments.


## Installation and Setup

The main experiments in Block-R1 were run on four AMD MI300X GPUs, each with 192 GB of memory. Block-R1 also supports NVIDIA GPUs.

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install dependencies for NVIDIA GPUs:

```bash
pip install -r requirements_h100.txt
```

Install dependencies for AMD MI300X (gfx942, ROCm 6.x):

```bash
pip install -r requirements_rocm.txt
```

Install dependencies for AMD MI355X (gfx950, ROCm 7.x):

```bash
pip install -r requirements_mi355x.txt
```

Install only one of the requirement files above for your machine class. Do not install more than one in the same environment.

Set data and Hugging Face cache paths:

```bash
export BASE_DATA=/path/to/data
export HF_HOME=/path/to/hf_cache
export HF_DATASETS_CACHE=/path/to/hf_cache
```

All scripts support SLURM systems. We recommend using at least 4 GPUs:

```bash
#SBATCH --gres=gpu:4
```

or configure GPU ids directly:

```bash
GPU_IDS=(0 1 2 3)
```

The models and datasets can be downloaded via Hugging Face using the links in the code.


## Quick Start

Clone the repository:

```bash
git clone https://github.com/YanJiangJerry/Block-R1.git
cd Block-R1
```

Install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate

# NVIDIA
pip install -r requirements_h100.txt

# or AMD MI300X (ROCm 6.x)
pip install -r requirements_rocm.txt

# or AMD MI355X (ROCm 7.x)
pip install -r requirements_mi355x.txt
```

Set your paths:

```bash
export BASE_DATA=/path/to/data
export HF_HOME=/path/to/hf_cache
export HF_DATASETS_CACHE=/path/to/hf_cache
```

Build the Block-R1 dataset:

```bash
bash block_r1_dataset.sh
```

Run multi-domain RL on Block-R1:

```bash
bash run_block_r1.sh
```

Run full RL training sweeps:

```bash
bash run_benchmark.sh
```

Run continual RL with CLD:

```bash
bash scripts/cld/cld_stable_drl.sh
```

Evaluate backbone or RL checkpoints:

```bash
bash eval_backbone.sh
```

Evaluate GURU-style checkpoints:

```bash
bash eval_guru.sh
```


## Repository Structure

```text
Block-R1/
├── Logo.png
├── block_r1_dataset.sh
├── run_block_r1.sh
├── run_benchmark.sh
├── eval_backbone.sh
├── eval_guru.sh
├── README.md
├── requirements_h100.txt
├── requirements_mi355x.txt
├── requirements_rocm.txt
├── data/                              # Store all data and model from Hugging Face
├── rl/                                # Main function entry
│   ├── block_r1.py
│   ├── run_train.py                   # single-/multi-domain training entrypoint
│   ├── run_multi_train.py             # R1 online multi-domain
│   ├── run_block_r1.py                # Block-R1 offline JSONL
│   ├── eval/
│   │   ├── eval.py                    # final benchmark eval
│   │   ├── eval_protocol.py           # shared train/test prompts & subsample
│   │   └── ...
│   └── trainers/
│       ├── diffu_grpo_trainer.py      # d1 / diffusion-GRPO
│       ├── wd1_grpo_trainer.py        # WD1
│       ├── gdpo_trainer.py / mdpo_trainer.py / espo_trainer.py
│       ├── stable_drl_trainer.py      # StableDRL
│       ├── just_grpo_trainer.py       # JustGRPO (AR rollout)
│       ├── d2_grpo_trainer.py         # d2 StepMerge
│       ├── opsd_trainer.py            # D-OPSD (self-distillation)
│       ├── gdsd_trainer.py            # GDSD (self-distillation)
│       ├── block_r1_trainer.py        # Block-R1 offline helpers
│       ├── hiblock_trainer.py         # HiBlock hierarchical block-size policy
│       ├── cld_trainer.py             # CLD continual RL
│       ├── cross_domain_generate.py   # R1 wrappers
│       ├── dynamic_generate.py        # b1 dynamic generation
│       ├── eval_callback.py
│       └── diffu_grpo_config.py
├── scripts/
│   ├── d1/ / grpo/ / wd1/ / gdpo/ / mdpo/ / stable_drl/ / espo/
│   ├── just_grpo/                     # JustGRPO recipes
│   ├── d2/                            # d2 + optional SFT recipes
│   ├── opsd/                          # D-OPSD self-distillation
│   ├── cld/                           # CLD continual RL recipes
│   └── gdsd/                          # GDSD self-distillation
├── logs/
├── sft/
├── dataset/
├── checkpoints/
└── results/
```


## Supported dLLM Models

Block-R1 supports 10 dLLM backbone models. All training and evaluation scripts accept Hugging Face model ids.

| Family | Hugging Face model id |
| --- | --- |
| GSAI-ML / LLaDA v1 | `GSAI-ML/LLaDA-8B-Base` |
| GSAI-ML / LLaDA v1 | `GSAI-ML/LLaDA-8B-Instruct` |
| GSAI-ML / LLaDA 1.5 | `GSAI-ML/LLaDA-1.5` |
| InclusionAI / LLaDA 2.0 Mini | `inclusionAI/LLaDA2.0-mini` |
| InclusionAI / LLaDA 2.1 Mini | `inclusionAI/LLaDA2.1-mini` |
| Dream-org / Dream v0 | `Dream-org/Dream-v0-Base-7B` |
| Dream-org / Dream v0 | `Dream-org/Dream-v0-Instruct-7B` |
| JetLM / SDAR | `JetLM/SDAR-8B-Chat-b32` |
| Gen-Verse / TraDo | `Gen-Verse/TraDo-8B-Instruct` |
| Gen-Verse / TraDo | `Gen-Verse/TraDo-8B-Thinking` |

For example, `eval_backbone.sh` loops over a configurable `MODEL_PATHS` array. The default model list includes LLaDA 1.5, SDAR, TraDo, Dream-7B, and LLaDA2 mini.


## Supported Methods

Block-R1 groups training recipes into **RL methods**, **self-distillation methods**, and **block-size scheduling** layers. Self-distillation (OPSD / GDSD) does **not** use a clipped policy-gradient / GRPO reward objective; it distills from on-policy denoising trajectories. RL methods (JustGRPO, d2, d1, WD1, …) optimize reward-weighted policy objectives.

### RL methods (`scripts/`)

| Directory | Method | Paper / notes |
| --- | --- | --- |
| `scripts/d1/` | d1 / Diffusion-GRPO (+ SFT) | *d1: Scaling Reasoning in Diffusion Large Language Models via Reinforcement Learning* |
| `scripts/grpo/` | Diffusion-GRPO | Same paper family as d1, without the SFT stage |
| `scripts/wd1/` | WD1 | *WD1: Weighted Policy Optimization for Reasoning in Diffusion Language Models* |
| `scripts/gdpo/` | GDPO | *Improving Reasoning for Diffusion Language Models via Group Diffusion Policy Optimization* |
| `scripts/mdpo/` | MDPO | *MDPO: Overcoming the Training-Inference Divide of Masked Diffusion Language Models* |
| `scripts/stable_drl/` | StableDRL | *Stabilizing Reinforcement Learning for Diffusion Language Models* |
| `scripts/espo/` | ESPO | *Principled RL for Diffusion LLMs Emerges from a Sequence-Level Perspective* |
| `scripts/just_grpo/` | JustGRPO | AR rollout (`block_length=1`) + exact AR logp; requires `--beta 0` |
| `scripts/d2/` | d2 (StepMerge) | N-segment denoising trajectory likelihood; optional SFT scripts `d2_SFT_*.sh` |
| `scripts/cld/` | CLD | *Decoding Trajectory Forgetting: Continual Reinforcement Learning for Diffusion Large Language Models via Trajectory Alignment* |

Example RL launches:

```bash
bash scripts/just_grpo/just_grpo_gsm8k.sh
bash scripts/d2/d2_SFT_gsm8k.sh   # SFT before d2 RL when required
```

### Self-distillation methods

**OPSD** (D-OPSD) and **GDSD** are on-policy **self-distillation** algorithms. They share the same `rl/run_train.py` entrypoint and can compose with b1 / HiBlock / R1, but their loss is distillation-based rather than reward-weighted GRPO:

| Directory | `--trainer_type` | What it optimizes | Unlike JustGRPO / d2 / d1 |
| --- | --- | --- | --- |
| `scripts/opsd/` | `opsd` / `b1_opsd` | On-policy trajectory **generalized JSD** between student and teacher denoising distributions | No clipped PG ratio on task reward; uses D-OPSD system prompts (`set_opsd_prompts`) for train and in-loop eval |
| `scripts/gdsd/` | `gdsd` / `b1_gdsd` | Guided **denoise-score MSE** with leave-one-out advantages | Score-matching style objective, not sequence-level GRPO |

```bash
# Self-distillation (single- or multi-domain)
bash scripts/opsd/opsd_single_domain.sh
bash scripts/opsd/opsd_multi_domain.sh
bash scripts/gdsd/gdsd_single_domain.sh
bash scripts/gdsd/gdsd_multi_domain.sh
```

Prompt / eval notes for self-distillation:

- OPSD replaces GSM/MATH/Countdown/Sudoku system prompts via `rl/data_utils.py` (`OPSD_*` prompts) and `rl/eval/eval_protocol.py` (`resolve_opsd_eval_system_prompt`).
- GDSD Sudoku eval aligns with the shared Sudoku benchmark prompt; the 256-question Sudoku subset uses `dataset/sudoku_eval_256_indices.json`.

### Trainer types (CLI)

Three entrypoints; pick by method family:

| Entry script | `--trainer_type` prefix | Purpose |
| --- | --- | --- |
| `rl/run_train.py` | `d1`, `wd1`, `just_grpo`, `d2`, `opsd`, `gdsd`, … / `hiblock_*` | Single- or multi-domain training on live HF loaders |
| `rl/run_multi_train.py` | `r1_*` | **R1**: online block-size bandit + multi-domain rewards (`--use_r1 true --r1_domains …`) |
| `rl/run_block_r1.py` | `block_r1_*` | **Block-R1**: offline `train.jsonl` with per-row `br1_best_block_size` |

Base algorithms on `run_train.py`:

| `--trainer_type` | Family | Notes |
| --- | --- | --- |
| `d1` / `b1_d1` | RL | Token-level clipped GRPO |
| `wd1` / `b1_wll` | RL | NSR+PSR reweighting |
| `gdpo` / `b1_gdpo` | RL | Sequence-level clipped ratio |
| `mdpo` / `b1_mdpo` | RL | Masked-diffusion policy opt. |
| `stable_drl` / `b1_stable_drl` | RL | SPG / SNIS objective |
| `espo` / `b1_espo` | RL | Sequence-level ELBO GRPO |
| `just_grpo` / `b1_just_grpo` | RL | AR rollout + exact AR logp (`beta=0`) |
| `d2` / `b1_d2` | RL | StepMerge trajectory GRPO |
| `opsd` / `b1_opsd` | **Self-distillation** | On-policy JSD distillation |
| `gdsd` / `b1_gdsd` | **Self-distillation** | Guided denoise-score MSE |

Supported bases for `d1`, `d2`, `wd1`, `stable_drl`, `opsd`, `gdsd`, `gdpo`, `mdpo`, `espo`, `just_grpo` (and corresponding `b1_*` / `block_r1_*` / `r1_*` aliases where applicable).

**R1** (`run_multi_train.py`): learns block-size policy online (Q-table / prototypes); no size-token prompt.

**Block-R1** (`run_block_r1.py`): each JSONL row carries `br1_best_block_size`. Build data with `bash block_r1_dataset.sh`, then e.g. `bash run_block_r1.sh` or `scripts/just_grpo/block_r1_just_grpo.sh`.

**CLD** (`--use_cld true`): continual RL over a stream of domains, adding a trajectory-alignment term on top of a base algorithm so earlier domains are retained. Scripts: `scripts/cld/cld_stable_drl.sh`, `scripts/cld/cld_stable_drl_llada2_lora.sh`.


### Block methods

Block methods set the generation block size and compose with any base algorithm above.

| `--trainer_type` | Method | Notes |
| --- | --- | --- |
| `b1_<base>` | **b1** | Dynamic block + `\block` format reward on any base above |
| `hiblock_<base>` | **HiBlock** | Hierarchical block-size policy for cross-domain generalisation |

**b1**: scripts prefixed with `b1_`, `block_b1_`, or `r1_b1_` under each method folder implement the b1 dynamic block-size recipe. The corresponding paper is *Break the Block: Dynamic-size Reasoning Blocks for Diffusion Large Language Models via Monotonic Entropy Descent with Reinforcement Learning*.

```bash
bash scripts/wd1/b1_wd1_countdown.sh
bash scripts/just_grpo/b1_just_grpo_sudoku.sh
```

**HiBlock**: the model predicts a block size before generating the body, trained to generalise that choice across domains over a candidate set (default `1,4,8,16,32,64`).

```bash
bash scripts/stable_drl/hiblock_stable_drl.sh
bash scripts/just_grpo/hiblock_just_grpo.sh
bash scripts/wd1/hiblock_wd1.sh
```

HiBlock multi-domain train (`--hiblock_domains`) covers keys in `DOMAIN_TRAIN_LOADER` (`gsm8k`, `math`, `countdown`, `sudoku`, `kodcode`, `mbpp`, `humaneval`, `mmlu`, `mmlu_pro`, `hellaswag`, `arc_c`, `arc_e`, `gpqa`, `knights_and_knaves`; not `guru`). Single-domain: `--hiblock_single_domain <key>`. For LLaDA2 / SDAR / TraDo / Dream set `attn_implementation=sdpa`. HiBlock uses `max_completion_length=259` (or auto-aligned) so the body left after the size prefix divides all candidates.


## Benchmark Domains and Data

Block-R1 supports 15 dataset settings. GURU follows Cheng et al., *Revisiting Reinforcement Learning for LLM Reasoning from a Cross-Domain Perspective*.

| Category | Dataset | Train size | Test size |
| --- | --- | ---: | ---: |
| Code generation | MBPP | 374 | 500 |
| Code generation | HumanEval | N/A | 164 |
| Code generation | KodCode | 9,285 | 500 |
| Mathematical reasoning | GSM8K | 7,473 | 1,319 |
| Mathematical reasoning | MATH500 | 7,500 | 500 |
| Mathematical reasoning | Countdown | 240,632 | 256 |
| Logical puzzles | Knights-and-Knaves | 6,200 | 700 |
| Logical puzzles | Sudoku | 1,000,000 | 256 |
| General capabilities | HellaSwag | 39,905 | 10,003 |
| General capabilities | MMLU | N/A | 14,042 |
| General capabilities | ARC-E | 2,251 | 2,376 |
| Advanced reasoning | MMLU-Pro | N/A | 12,032 |
| Advanced reasoning | ARC-C | 1,119 | 1,172 |
| Advanced reasoning | GPQA | N/A | 448 |
| Cross-domain RL for LLMs | GURU | 91.9K | N/A |

Eval keys in code include:

```text
gsm8k, math, countdown, sudoku, mbpp, humaneval, kodcode,
knights_and_knaves, hellaswag, mmlu, arc_e, arc_c, mmlu_pro,
gpqa
```

Additionally, GURU-aware training is supported via `scripts/*/r1_*_guru.sh` and `eval_guru.sh`.


## Block-R1 Dataset

The Block-R1 dataset is released on Hugging Face:

```text
https://huggingface.co/datasets/dLLM-R1/Block-R1
```

The main training dataset file is:

```text
train.jsonl
```

Each sample is constructed from multi-block signals and selected according to the best A minus B block. The dataset is designed for multi-domain RL training of diffusion large language models. Please download it and place it into dataset/multi/block_r1_A_gt_B_multi_train.


## Pipeline

Block-R1 follows a complete pipeline:

```text
Block-R1 Dataset Construction -> Multi-Domain RL -> Benchmark Evaluation
```

### 1. Build the Block-R1 dataset

`block_r1_dataset.sh` is a **two-stage** driver that (1) materializes multi-block reward signals on TRAIN splits, then (2) exports a `train.jsonl` for Block-R1 training.

Stage 1 runs multi-block evaluation (via `python -m rl.block_r1 eval_multi_block ...`) and writes reward shards under the script’s `OUTPUT_DIR` (default: `./dataset/multi` under this repo).

Stage 2 exports `train.jsonl` (via `python -m rl.block_r1 build_block_r1 ...`) by selecting examples where **model A** beats **model B** at the block that maximizes \((A-B)\).

In `block_r1_dataset.sh`, the key variables you will typically edit are:

```bash
MODELS              # stage-1: backbone model list to run eval_multi_block on
DATASETS            # stage-1/2: comma-separated dataset keys (e.g., gsm8k,math,...)
BLOCK_SIZES         # stage-1/2: comma-separated block sizes
OUTPUT_DIR          # stage-1/2: output root (edit for your filesystem)
MODEL_A MODEL_B     # stage-2: pair for (A-B) selection in build_block_r1
MULTI_TRAIN_SUBDIR  # stage-2: where train.jsonl will be written under OUTPUT_DIR
```

Run:

```bash
bash block_r1_dataset.sh
```

### 2. Multi-domain RL on Block-R1

`run_block_r1.sh` launches representative Block-R1 multi-domain jobs using method entrypoints under `scripts/`.

```bash
bash run_block_r1.sh
```

You can also pass explicit script paths to override the default list:

```bash
bash run_block_r1.sh scripts/just_grpo/block_r1_just_grpo.sh
bash run_block_r1.sh scripts/opsd/block_r1_opsd.sh
```

### 3. Full RL training sweeps

`run_benchmark.sh` sequentially runs a large set of method training scripts under `scripts/`.

It covers d1, GRPO, WD1, GDPO, MDPO, StableDRL, ESPO, JustGRPO, d2, OPSD, GDSD, b1, and HiBlock.

```bash
bash run_benchmark.sh
```

You can override the default list by passing script paths:

```bash
bash run_benchmark.sh scripts/just_grpo/just_grpo_gsm8k.sh scripts/opsd/opsd_single_domain.sh
```

### 4. Evaluation

`eval_backbone.sh` evaluates either (a) the raw backbone (`CKPT_STEP=0`) or (b) a specific RL checkpoint (`CKPT_STEP>0`) by launching a **multi-GPU** `torch.distributed.run` job that runs `rl/eval/eval.py`.

Set `CKPT_STEP=0` to report base or instruct backbone metrics.

Set a nonzero checkpoint step and matching `METHOD` and `TRAIN_DATASET` to evaluate RL checkpoints under `checkpoints/`.

```bash
bash eval_backbone.sh
```

Configure the following variables in the script header:

```bash
MODEL_PATHS
EVAL_DATASETS
GEN_LENGTHS
GPU_IDS
CKPT_STEP
METHOD
TRAIN_DATASET
```

### 5. Optional GURU evaluation

For models trained with GURU-style run names, such as `r1_wd1_guru`, use:

```bash
bash eval_guru.sh
```

Configure:

```bash
GURU_RUN_NAME
CKPT_STEPS
MODEL_PATH
```

### 6. b1: dynamic-size block training

Scripts prefixed with `b1_*` apply the **b1** dynamic-size block mechanism on top of an existing recipe (RL **or** self-distillation). They live under `scripts/<base_method>/b1_<base_method>_<dataset>.sh`, where:

- `<base_method>` selects the underlying algorithm (e.g. `wd1`, `stable_drl`, `just_grpo`, `d2`, `opsd`, `gdsd`); the corresponding `--trainer_type` is set inside each script.
- `<dataset>` is one of `countdown`, `gsm8k`, `math`, `sudoku`, `kodcode`, `mbpp`, `humaneval`, `knights_and_knaves`.

Run a single recipe directly:

```bash
bash scripts/wd1/b1_wd1_countdown.sh
bash scripts/just_grpo/b1_just_grpo_sudoku.sh
```

Or dispatch a subset through `run_benchmark.sh`:

```bash
bash run_benchmark.sh scripts/wd1/b1_wd1_countdown.sh scripts/wd1/b1_wd1_gsm8k.sh
```

Inside a `b1_*` script, the variables you typically edit are:

```bash
MODEL_NAME       # backbone (e.g. GSAI-ML/LLaDA-8B-Instruct)
DATASET          # one of countdown, gsm8k, math, sudoku, kodcode, mbpp, humaneval, knights_and_knaves
NUM_ITER         # policy-gradient inner-update iterations (RL methods)
RUN_NAME         # auto-built as b1_<base_method>_<dataset>
```


### 7. HiBlock: hierarchical block-size policy

Scripts prefixed with `hiblock_` apply the **HiBlock** recipe, in which the model predicts a block size before generating the body and is trained to generalise that choice across domains. HiBlock composes with the same base algorithms as the other block schedules.

Run a single recipe directly:

```bash
bash scripts/stable_drl/hiblock_stable_drl.sh
bash scripts/just_grpo/hiblock_just_grpo.sh
bash scripts/wd1/hiblock_wd1.sh
```

Inside a `hiblock_*` script, the variables you typically edit are:

```bash
MODEL_NAME                  # backbone (e.g. GSAI-ML/LLaDA-8B-Instruct)
DATASET                     # single-domain dataset key
HIBLOCK_DOMAINS             # multi-domain training keys
HIBLOCK_CANDIDATES          # candidate block sizes, default 4,8,16,32,64,128
HIBLOCK_EFFICIENCY_WEIGHT   # weight on the block-size efficiency term
HIBLOCK_INFER_FALLBACK      # block size used when inference cannot decide
HIBLOCK_LEAVE_OUT           # drop one domain from training, keep selection on the rest
```

Ten percent of each training domain is held out for the accuracy logged every `eval_steps`, which is what checkpoint selection reads. This applies to every method in the repo. The held-out rows are removed from the training split, so the two never overlap, and no benchmark test set feeds checkpoint selection. Set `BLOCKR1_HELDOUT_FRACTION` to change the fraction, or `0` to train on the full split and fall back to the benchmark set for the logged accuracy.

Checkpoints are written every `save_steps` and none is promoted automatically: pick the step with the best held-out accuracy from the training log and pass that directory to the next stage. `load_best_model_at_end` is deliberately left off because it is incompatible with exact resume.

Test a HiBlock checkpoint with the same two-phase decode it was trained under, otherwise the block size falls back to a fixed `block_size`:

```bash
HIBLOCK_EVAL=1 bash eval_backbone.sh
```

### 8. CLD: continual RL over a domain stream

**CLD** adds a trajectory-alignment objective on top of a base RL algorithm so that a model trained on a stream of domains retains the earlier ones. Enable it with `--use_cld true`; it is orthogonal to `--trainer_type`.

One invocation trains one stage. Run the stages in order and warm start each stage from the adapter the previous one selected; the alignment memory written beside that checkpoint is loaded with it. `MODEL_NAME` always stays the base model: pointing it at a checkpoint would load the adapter and then have PEFT overwrite it with a freshly initialised one.

```bash
DATASET=knights_and_knaves CLD_STAGE_ID=round-1 \
  bash scripts/cld/cld_stable_drl.sh
DATASET=math CLD_STAGE_ID=round-2 \
  INIT_ADAPTER_PATH=checkpoints/<run_name>/round-1/<model>/checkpoint-<best> \
  bash scripts/cld/cld_stable_drl.sh
DATASET=kodcode CLD_STAGE_ID=round-3 \
  INIT_ADAPTER_PATH=checkpoints/<run_name>/round-2/<model>/checkpoint-<best> \
  bash scripts/cld/cld_stable_drl.sh
```

Pick `<best>` from the held-out validation accuracy logged every `eval_steps`. Every checkpoint carries the `dcl_memory.json` written at that step, and `INIT_ADAPTER_PATH` loads that file, so the weights and the memory always come from the same step. Set `CLD_MEMORY_PATH` only to override that pairing.

A missing `CLD_MEMORY_PATH` starts the stage with empty memory instead of failing, so check the file after round 1.

A LLaDA2 backbone with LoRA uses `scripts/cld/cld_stable_drl_llada2_lora.sh` with the same stage pattern.


## SFT

Supervised fine-tuning entry points are under `sft/`.

For example:

```bash
bash sft/run_sft.sh
```

Use SFT when the corresponding recipe requires supervised fine-tuning before RL, such as d1 or d2 (`scripts/d2/d2_SFT_*.sh`).


## Performance

Block-R1 focuses on one-shot evaluation under both backbone and RL checkpoint in a fair and consistent settings for all methods. The benchmark is supported to report:

- Base or instruct backbone performance.
- Single-domain RL performance.
- Multi-domain RL performance.
- Block-R1 training performance.
- b1 / HiBlock performance.

Please refer to the corresponding paper for detailed experimental results.


## References and Related Resources

This benchmark builds on open-sourced RL algorithms, models, and datasets. **We sincerely thank all the authors listed below for their awesome work**, which makes the codebase possible. The included methods are:

### RL Methods and Algorithms for dLLMs Post-training

- **Diffusion-GRPO / d1**: S. Zhao et al., *d1: Scaling Reasoning in Diffusion Large Language Models via Reinforcement Learning*, NeurIPS 2025.
- **WD1**: X. Tang et al., *WD1: Weighted Policy Optimization for Reasoning in Diffusion Language Models*, ICLR 2026.
- **GDPO**: K. Rojas et al., *Improving Reasoning for Diffusion Language Models via Group Diffusion Policy Optimisation*, ICLR 2026.
- **MDPO**: H. He et al., *MDPO: Overcoming the Training-Inference Divide of Masked Diffusion Language Models*, arXiv:2508.13148, 2025.
- **SPG**: C. Wang et al., *SPG: Sandwiched Policy Gradient for Masked Diffusion Language Models*, ICLR 2026.
- **ESPO**: J. Ou et al., *Principled RL for Diffusion LLMs Emerges from a Sequence-Level Perspective*, ICLR 2026.
- **StableDRL**: J. Zhong et al., *Stabilising Reinforcement Learning for Diffusion Language Models*, arXiv:2603.06743, 2026.
- **JustGRPO**: Z. Ni et al., *The Flexibility Trap: Rethinking the Value of Arbitrary Order in Diffusion Language Models*, ICML 2026 Best Paper.
- **d2**: G. Wang et al., *d2: Improving Reasoning in Diffusion Language Models via Trajectory Likelihood Estimation*, ICML 2026.
- **CLD**: Y. Jiang et al., *Decoding Trajectory Forgetting: Continual Reinforcement Learning for Diffusion Large Language Models via Trajectory Alignment*, ICLR 2027.

### Self-distillation Methods for dLLMs Post-training

- **D-OPSD**: D. Jiang et al., *D-OPSD: On-Policy Self-Distillation for Continuously Tuning Step-Distilled Diffusion Models*, arXiv:2605.05204, 2026.
- **GDSD**: X. Tang et al., *GDSD: Reinforcement Learning as Guided Denoiser Self-Distillation for Diffusion Language Models*, arXiv:2605.29398, 2026.

### Datasets and Cross-domain RL Evaluation

- **GURU**: Z. Cheng et al., *Revisiting Reinforcement Learning for LLM Reasoning from a Cross-Domain Perspective*, NeurIPS 2025.

### Dynamic-size Generation

- **b1**: Y. Jiang et al., *Break the Block: Dynamic-size Reasoning Blocks for Diffusion Large Language Models via Monotonic Entropy Descent with Reinforcement Learning*, ICML 2026.
- **HiBlock**: Y. Jiang et al., *HiBlock: Learning Hierarchical Block-Size Policy for Cross-Domain Generalisation in Diffusion Large Language Models*, ICLR 2027.


## Citation

If you use this benchmark, please cite b1 and Block-R1.

```bibtex
@article{jiang2026breakblock,
  title={{Break the Block: Dynamic-size Reasoning Blocks for Diffusion Large Language Models via Monotonic Entropy Descent with Reinforcement Learning}},
  author={Jiang, Yan and Qiu, Ruihong and Huang, Zi},
  journal={arXiv preprint arXiv:2605.02263},
  year={2026}
}

@article{jiang2026blockr1,
  title={{Block-R1: Rethinking the Role of Block Size in Multi-domain Reinforcement Learning for Diffusion Large Language Models}},
  author={Jiang, Yan and Qiu, Ruihong and Huang, Zi},
  journal={arXiv preprint arXiv:2605.11726},
  year={2026}
}

```
