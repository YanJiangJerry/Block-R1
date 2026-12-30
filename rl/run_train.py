# import time
# from transformers import TrainerCallback

# class FlopsProfilerCallback(TrainerCallback):
#     def on_step_begin(self, args, state, control, model=None, **kwargs):
#         if state.global_step == 3:
#             try:
#                 from deepspeed.profiling.flops_profiler import FlopsProfiler

#                 self.prof = FlopsProfiler(model)
#                 self.prof.start_profile()
#                 self.start_time = time.time()
#                 print(
#                     f"\n[FLOPs Profiler] Started profiling at Global Step {state.global_step}..."
#                 )
#             except ImportError:
#                 print(
#                     "\n[FLOPs Profiler] DeepSpeed not found, skipping FLOPs calculation."
#                 )

#     def on_step_end(self, args, state, control, model=None, **kwargs):
#         if state.global_step in [3, 4] and hasattr(self, "prof"):
#             self.prof.stop_profile()
#             end_time = time.time()
#             duration = end_time - self.start_time

#             flops = self.prof.get_total_flops()
#             params = self.prof.get_total_params()

#             print(f"\n{'='*40}")
#             print(f"[FLOPs Profiler] Step {state.global_step} Stats:")
#             print(f"  Total FLOPs: {flops:.2e}")
#             print(f"  Time Cost  : {duration:.2f} s")
#             if duration > 0:
#                 print(f"  Throughput : {flops / duration:.2e} FLOPs/s")
#             print(f"{'='*40}\n")

#             self.prof.end_profile()
#             del self.prof


import os
import warnings
import logging
import inspect


# Set PYTHONWARNINGS env var so subprocesses and early imports respect it
os.environ.setdefault("PYTHONWARNINGS", "ignore")
# Ignore all warnings via the warnings module
warnings.simplefilter("ignore")
warnings.filterwarnings("ignore")


# Replace warnings.showwarning and warnings.warn with no-ops to silence any direct calls
def _noop_showwarning(*_args, **_kwargs):
    return


def _noop_warn(*_args, **_kwargs):
    return


warnings.showwarning = _noop_showwarning
warnings.warn = _noop_warn
# Configure logging to show only ERROR or higher to silence warning-level logs
logging.basicConfig(level=logging.ERROR)
logging.getLogger().setLevel(logging.ERROR)
# Additionally silence noisy libraries explicitly (optional)
for _name in [
    "transformers",
    "torch",
    "pydantic",
    "torch.distributed.run",
    "accelerate",
]:
    try:
        logging.getLogger(_name).setLevel(logging.ERROR)
    except Exception:
        pass

import torch
import torch.distributed as dist
import wandb

from data_utils import (
    OPSD_CTD_SYSTEM_PROMPT,
    OPSD_GSM_SYSTEM_PROMPT,
    OPSD_SUDOKU_SYSTEM_PROMPT,
    get_countdown_questions,
    build_opsd_loader_map,
    get_countdown_questions_opsd,
    get_gsm8k_questions,
    get_gsm8k_questions_opsd,
    set_opsd_prompts,
    get_math_questions,
    get_math_questions_opsd,
    get_sudoku_questions,
    get_sudoku_questions_opsd,
    get_mbpp_questions,
    get_humaneval_questions,
    get_kodcode_light_rl_10k,
    get_mmlu_questions,
    get_mmlu_pro_questions,
    get_hellaswag_questions,
    get_arc_c_questions,
    get_arc_e_questions,
    get_gpqa_questions,
    get_knights_and_knaves_questions,
    set_random_seed,
    set_trainer_type,
    apply_block_grpo_prompt_suffixes,
)
from peft import LoraConfig

from rl.trainers.train_utils import ensure_robust_lora_config_patch

ensure_robust_lora_config_patch()

# ---------------------------------------------------------------------------
# Compatibility shim: inject TransformersKwargs into transformers.utils if the
# installed version does not provide it (required by LLaDA2.x-mini remote code).
# This is a no-op when TransformersKwargs already exists (newer transformers).
# ---------------------------------------------------------------------------
import transformers.utils as _transformers_utils

if not hasattr(_transformers_utils, "TransformersKwargs"):
    from typing import TypedDict

    class TransformersKwargs(TypedDict):
        pass

    _transformers_utils.TransformersKwargs = TransformersKwargs

from reward_func import (
    boxed_and_answer_tags_format_reward,
    correctness_reward_func,
    correctness_reward_func_math,
    countdown_reward_func,
    int_reward_func,
    soft_format_reward_func,
    strict_format_reward_func,
    sudoku_reward_func,
    xmlcount_reward_func,
    block_format_reward,
    code_reward_func,
    get_code_format_reward,
    code_reward,
    mc_reward_func,
    knights_knaves_reward_func,
)

from transformers import (
    AutoModel,
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from trl import ModelConfig, TrlParser

from rl.trainers.diffu_grpo_config import DiffuGRPOConfig

from rl.trainers.diffu_grpo_trainer import DiffuGRPOTrainer
from rl.trainers.d2_grpo_trainer import D2GRPOTrainer
from rl.trainers.stable_drl_trainer import StableDRLTrainer
from rl.trainers.opsd_trainer import OPSDTrainer
from rl.trainers.gdsd_trainer import GDSDTrainer
from rl.trainers.eval_callback import (
    AccuracyEvalCallback,
    BlockGRPOAccuracyEvalCallback,
    BlockGRPOPredictEvalCallback,
    BlockMemoryAccuracyEvalCallback,
    block_grpo_per_domain_eval_callback,
    block_memory_per_domain_eval_callback,
)
from rl.trainers.rev_grpo_ref_pol_trainer import RevDiffuRefPolGRPOTrainer
from rl.trainers.wd1_grpo_trainer import RevDiffuGRPOTrainer
from rl.trainers.rev_grpo_trainer_psr import RevPSRDiffuGRPOTrainer
from rl.trainers.gdpo_trainer import GDPOTrainer
from rl.trainers.mdpo_trainer import MDPOTrainer
from rl.trainers.espo_trainer import ESPOTrainer
from rl.trainers.just_grpo_trainer import JustGRPOTrainer
from rl.trainers.block_grpo_trainer import get_block_grpo_trainer
from rl.trainers.block_memory_trainer import get_block_memory_trainer
from rl.trainers.hiblock_trainer import get_hiblock_trainer
from rl.cld_objective import cld_is_active

from rl.trainers.cross_domain_generate import create_multi_domain_reward_func
from rl.run_multi_train import (
    DOMAIN_REWARD_MAP,
    DOMAIN_TRAIN_LOADER,
    create_multi_domain_dataset,
)

from rl.eval.countdown import CTDDataset
from rl.eval.gsm8k import GSM8KDataset
from rl.eval.math500 import MATH500Dataset
from rl.eval.sudoku import SudokuDataset
from rl.eval.mbpp import MBPPDataset
from rl.eval.humaneval import HumanEvalDataset
from rl.eval.kodcode import KodCodeDataset
from rl.eval.mmlu import MMLUDataset
from rl.eval.mmlu_pro import MMLUProDataset
from rl.eval.hellaswag import HellaSwagDataset
from rl.eval.arc_c import ARCCDataset
from rl.eval.arc_e import ARCEDataset
from rl.eval.gpqa import GPQADataset
from rl.eval.knights_and_knaves import KnightsAndKnavesDataset
from rl.eval.eval_protocol import TRAINING_EVAL_SUBSAMPLE, build_eval_dataset_kwargs


# Evaluation data from eval/*.py
DATASET_MAP = {
    "gsm8k": GSM8KDataset,
    "math": MATH500Dataset,
    "countdown": CTDDataset,
    "sudoku": SudokuDataset,
    "mbpp": MBPPDataset,
    "humaneval": HumanEvalDataset,
    "kodcode": KodCodeDataset,  # Default use last 500 samples of KodCode for testing
    "mmlu": MMLUDataset,
    "mmlu_pro": MMLUProDataset,
    "hellaswag": HellaSwagDataset,
    "arc_c": ARCCDataset,
    "arc_e": ARCEDataset,
    "gpqa": GPQADataset,
    "knights_and_knaves": KnightsAndKnavesDataset,
}
# Back-compat alias for block-grpo per-domain eval dataset construction.
SUB_SAMPLE_MAP = TRAINING_EVAL_SUBSAMPLE

def is_main_process():
    return not dist.is_initialized() or dist.get_rank() == 0


def _training_attn_block_length(grpo_config) -> int:
    """Block size for SDAR/LLaDA2 attention patches during training forwards."""
    tt = str(getattr(grpo_config, "trainer_type", "") or "").lower()
    if "just_grpo" in tt:
        return int(getattr(grpo_config, "just_grpo_rollout_block_length", 1))
    if tt.startswith("block_grpo_"):
        return int(getattr(grpo_config, "block_length", 32))
    return int(getattr(grpo_config, "block_length", 32))


def _init_block_grpo_prompts_and_length(grpo_config) -> None:
    """Apply Block-GRPO prompts before dataset map(); align completion length for candidates."""
    from rl.trainers.block_grpo_utils import (
        align_max_completion_length,
        estimate_max_prefix_tokens,
        parse_candidate_str,
    )

    tt = str(getattr(grpo_config, "trainer_type", "") or "").lower()
    if not tt.startswith("block_grpo_"):
        return
    set_trainer_type("block_grpo")
    raw = getattr(grpo_config, "block_grpo_block_size_candidates", "1,4,8,16,32,64")
    cands = parse_candidate_str(raw) or [1, 4, 8, 16, 32, 64]
    apply_block_grpo_prompt_suffixes(cands)
    old_mc = int(grpo_config.max_completion_length)
    new_mc = align_max_completion_length(
        old_mc, cands, max_prefix_tokens=estimate_max_prefix_tokens(cands)
    )
    if new_mc != old_mc and is_main_process():
        print(
            f"[Block-GRPO] Adjusted max_completion_length {old_mc} -> {new_mc} "
            f"so body length divides all candidates {cands}"
        )
    grpo_config.max_completion_length = new_mc


def _init_hiblock_prompts_and_length(grpo_config) -> None:
    """Apply HiBlock prompts before dataset map(); align completion length for candidates."""
    from rl.trainers.hiblock_utils import (
        align_max_completion_length,
        estimate_max_prefix_tokens,
        parse_candidate_str,
        set_active_hiblock_candidates,
    )

    tt = str(getattr(grpo_config, "trainer_type", "") or "").lower()
    if not tt.startswith("hiblock_"):
        return
    set_trainer_type("hiblock")
    min_prompt_length = int(getattr(grpo_config, "hiblock_min_prompt_length", 0) or 0)
    single_domain = str(
        getattr(grpo_config, "hiblock_single_domain", "") or ""
    ).strip().lower()
    if min_prompt_length > 0 and single_domain in {"kodcode", "mbpp", "humaneval"}:
        min_prompt_length = max(min_prompt_length, 1024)
    current_prompt_length = getattr(grpo_config, "max_prompt_length", None)
    if (
        min_prompt_length > 0
        and current_prompt_length is not None
        and int(current_prompt_length) < min_prompt_length
    ):
        grpo_config.max_prompt_length = min_prompt_length
    raw = getattr(grpo_config, "hiblock_block_size_candidates", "1,4,8,16,32,64")
    cands = parse_candidate_str(raw) or [1, 4, 8, 16, 32, 64]
    set_active_hiblock_candidates(cands)
    grpo_config.max_completion_length = align_max_completion_length(
        int(grpo_config.max_completion_length),
        cands,
        max_prefix_tokens=estimate_max_prefix_tokens(cands),
    )


def main(grpo_config, model_config):
    # Set seed for reproducibility
    set_random_seed(grpo_config.seed)
    tt_init = str(getattr(grpo_config, "trainer_type", "") or "").lower()
    if tt_init.startswith("block_grpo_"):
        _init_block_grpo_prompts_and_length(grpo_config)
    elif tt_init.startswith("hiblock_"):
        _init_hiblock_prompts_and_length(grpo_config)
    elif tt_init.startswith("block_memory_"):
        set_trainer_type(tt_init.replace("block_memory_", "", 1).strip())
    elif "opsd" in tt_init:
        set_opsd_prompts()
    else:
        set_trainer_type(grpo_config.trainer_type)

    tt_is_opsd = "opsd" in tt_init

    # Load dataset and reward functions
    val_dataset = None
    if grpo_config.dataset == "gsm8k":
        if tt_is_opsd:
            dataset = get_gsm8k_questions_opsd(
                "train", add_ref=bool(getattr(grpo_config, "opsd_add_ref", False))
            )
        else:
            dataset = get_gsm8k_questions("train")
        # Format reward + correctness reward
        reward_functions = [
            xmlcount_reward_func,
            int_reward_func,
            correctness_reward_func,
        ]

    elif grpo_config.dataset == "math":
        if tt_is_opsd:
            dataset = get_math_questions_opsd(
                "train", add_ref=bool(getattr(grpo_config, "opsd_add_ref", False))
            )
        else:
            dataset = get_math_questions("train")
        # Format reward + correctness reward
        reward_functions = [
            correctness_reward_func_math,
            boxed_and_answer_tags_format_reward,
        ]

    elif grpo_config.dataset == "countdown":
        dataset = (
            get_countdown_questions_opsd("train") if tt_is_opsd else get_countdown_questions("train")
        )
        # Small data for quick test
        reward_functions = [
            countdown_reward_func,
        ]

    elif grpo_config.dataset == "sudoku":
        dataset = get_sudoku_questions_opsd() if tt_is_opsd else get_sudoku_questions()
        # Small data for quick test
        reward_functions = [
            sudoku_reward_func,
        ]

    elif grpo_config.dataset == "mbpp":
        # Train on KodCode (larger); evaluate on MBPP benchmark.
        dataset = get_kodcode_light_rl_10k("train")
        code_format = get_code_format_reward(language="python")
        reward_functions = [code_format, code_reward]

    elif grpo_config.dataset == "humaneval":
        # Use KodCode as training set (larger), HumanEval for evaluation
        dataset = get_kodcode_light_rl_10k("train")
        code_format = get_code_format_reward(language="python")
        reward_functions = [code_format, code_reward]

    elif grpo_config.dataset == "kodcode":
        dataset = get_kodcode_light_rl_10k("train")
        code_format = get_code_format_reward(language="python")
        reward_functions = [code_format, code_reward]

    elif grpo_config.dataset == "mmlu":
        dataset = get_mmlu_questions(
            "auxiliary_train"
        )  # Use auxiliary_train for training
        reward_functions = [mc_reward_func]

    elif grpo_config.dataset == "mmlu_pro":
        # MMLU-Pro has only 70 validation samples, use MMLU's auxiliary_train for training
        # Evaluation will still be on MMLU-Pro test set
        dataset = get_mmlu_questions("auxiliary_train")
        reward_functions = [mc_reward_func]

    elif grpo_config.dataset == "hellaswag":
        dataset = get_hellaswag_questions("train")
        reward_functions = [mc_reward_func]

    elif grpo_config.dataset == "arc_c":
        dataset = get_arc_c_questions("train")
        reward_functions = [mc_reward_func]

    elif grpo_config.dataset == "arc_e":
        dataset = get_arc_e_questions("train")
        reward_functions = [mc_reward_func]

    elif grpo_config.dataset == "gpqa":
        # GPQA has only 448 examples (train split only), use MMLU auxiliary_train for RL training
        # Evaluation will be on the GPQA test set
        dataset = get_mmlu_questions("auxiliary_train")
        reward_functions = [mc_reward_func]

    elif grpo_config.dataset == "knights_and_knaves":
        dataset = get_knights_and_knaves_questions("train")
        reward_functions = [knights_knaves_reward_func]

    # For b1_wll and b1_d1, add block format reward
    # if grpo_config.trainer_type in ["b1_d1", "b1_wll"]:
    #     reward_functions.append(block_format_reward)

    # Shuffle dataset with fixed seed for reproducibility (except mbpp which has fixed train split)
    # if grpo_config.dataset != "mbpp":
    #     dataset = dataset.shuffle(seed=grpo_config.seed)
    dataset = dataset.shuffle(seed=grpo_config.seed)

    # Split training set
    if grpo_config.dataset in ["countdown", "sudoku"]:
        train_set = dataset.select(range(0, len(dataset) - 500))
    else:
        train_set = dataset

    # ------------------------------------------------------------------
    # Block-GRPO / Block-Memory / OPSD: multi-domain training (equal mixing).
    # ------------------------------------------------------------------
    tt_block = str(getattr(grpo_config, "trainer_type", "") or "").lower()
    opsd_doms_raw = getattr(grpo_config, "opsd_domains", None)
    gdsd_doms_raw = getattr(grpo_config, "gdsd_domains", None)
    hiblock_doms_raw = getattr(grpo_config, "hiblock_domains", None)
    _block_multi = (
        bool(getattr(grpo_config, "use_block_grpo", False))
        or bool(getattr(grpo_config, "use_block_memory", False))
        or tt_block.startswith("block_grpo_")
        or tt_block.startswith("block_memory_")
        or (tt_block in ("opsd", "b1_opsd") and opsd_doms_raw)
        or (tt_block in ("gdsd", "b1_gdsd") and gdsd_doms_raw)
        or (tt_block.startswith("hiblock_") and hiblock_doms_raw)
    )
    if _block_multi:
        doms_raw = hiblock_doms_raw if tt_block.startswith("hiblock_") else (
            getattr(grpo_config, "block_grpo_domains", None)
            or getattr(grpo_config, "block_memory_domains", None)
            or opsd_doms_raw
            or gdsd_doms_raw
            or hiblock_doms_raw
        )
        single_dom = (
            getattr(grpo_config, "block_grpo_single_domain", None)
            or getattr(grpo_config, "hiblock_single_domain", None)
        )
        if single_dom:
            domain_names = [str(single_dom).strip()]
        elif doms_raw:
            domain_names = [d.strip() for d in str(doms_raw).split(",") if d.strip()]
        else:
            domain_names = []

        tt_l = str(getattr(grpo_config, "trainer_type", "") or "").lower()
        if tt_l.startswith("block_memory_"):
            base_algo = tt_l.replace("block_memory_", "", 1).strip()
            set_trainer_type(base_algo)

        eval_only_train_aliases = {"humaneval"}
        bad_train = [d for d in domain_names if d in eval_only_train_aliases]
        if bad_train and is_main_process():
            print(
                f"[Block-GRPO] WARNING: training domain(s) {bad_train} use proxy train data "
                f"(not the benchmark train split). Prefer adding them to "
                f"--block_grpo_eval_domains only."
            )

        if len(domain_names) > 1:
            unknown = [d for d in domain_names if d not in DOMAIN_REWARD_MAP]
            if unknown:
                raise ValueError(
                    f"[Block] Unknown domain(s) in block domain list: {unknown}. "
                    f"Available: {list(DOMAIN_REWARD_MAP.keys())}"
                )
            if is_main_process():
                print(f"[Block] Multi-domain training enabled: domains={domain_names}")
            if tt_block.startswith("hiblock_"):
                _balance = bool(getattr(grpo_config, "hiblock_balance_domains", True))
            elif opsd_doms_raw:
                _balance = bool(getattr(grpo_config, "opsd_balance_domains", True))
            else:
                _balance = bool(getattr(grpo_config, "block_grpo_balance_domains", True))
            if "opsd" in tt_l:
                # OPSD variants (opsd / b1_opsd / block_grpo_opsd / block_memory_opsd):
                # d-OPSD domains use aligned loaders; others keep DOMAIN_TRAIN_LOADER.
                opsd_loader_map = build_opsd_loader_map(
                    DOMAIN_TRAIN_LOADER,
                    add_ref=bool(getattr(grpo_config, "opsd_add_ref", False)),
                )
                train_set = create_multi_domain_dataset(
                    domain_names,
                    seed=grpo_config.seed,
                    balance_domains=_balance,
                    loader_map=opsd_loader_map,
                )
            else:
                train_set = create_multi_domain_dataset(
                    domain_names,
                    seed=grpo_config.seed,
                    balance_domains=_balance,
                )
            active_reward_map = {d: DOMAIN_REWARD_MAP[d] for d in domain_names}
            unified_reward_func = create_multi_domain_reward_func(active_reward_map)
            reward_functions = [unified_reward_func]
        elif len(domain_names) == 1:
            dom0 = domain_names[0]
            if dom0 not in DOMAIN_REWARD_MAP:
                raise ValueError(
                    f"[Block] Unknown single domain {dom0!r}. "
                    f"Available: {list(DOMAIN_REWARD_MAP.keys())}"
                )
            if dom0 not in DOMAIN_TRAIN_LOADER:
                raise ValueError(
                    f"[Block] No train loader for domain {dom0!r}. "
                    f"Available: {list(DOMAIN_TRAIN_LOADER.keys())}"
                )
            if grpo_config.dataset != dom0 and is_main_process():
                print(
                    f"[Block] Single-domain training: using domain={dom0} "
                    f"(overriding --dataset={grpo_config.dataset} for train/eval routing)"
                )
            grpo_config.dataset = dom0
            if "opsd" in tt_l:
                opsd_loader_map = build_opsd_loader_map(
                    DOMAIN_TRAIN_LOADER,
                    add_ref=bool(getattr(grpo_config, "opsd_add_ref", False)),
                )
                train_set = create_multi_domain_dataset(
                    [dom0],
                    seed=grpo_config.seed,
                    balance_domains=False,
                    loader_map=opsd_loader_map,
                )
            else:
                train_set = create_multi_domain_dataset(
                    [dom0],
                    seed=grpo_config.seed,
                    balance_domains=False,
                )
            unified_reward_func = create_multi_domain_reward_func(
                {dom0: DOMAIN_REWARD_MAP[dom0]}
            )
            reward_functions = [unified_reward_func]
            if is_main_process():
                print(f"[Block] Single-domain training: {dom0} ({len(train_set)} samples)")

    # Held-out slice of the training domain for checkpoint selection. Placed after
    # every train_set branch. The data is pre-shuffled, so the tail is a random split.
    _heldout_fraction = float(os.environ.get("BLOCKR1_HELDOUT_FRACTION", "0.1") or 0)
    heldout_set = None
    if _heldout_fraction > 0:
        if not 0 < _heldout_fraction < 1:
            raise ValueError("BLOCKR1_HELDOUT_FRACTION must be between 0 and 1")
        _total = len(train_set)
        _n_held = max(1, min(int(round(_total * _heldout_fraction)), _total - 1))
        heldout_set = train_set.select(range(_total - _n_held, _total))
        train_set = train_set.select(range(0, _total - _n_held))
        if is_main_process():
            print(
                f"[Split] {grpo_config.dataset}: held out {len(heldout_set)} of "
                f"{_total} examples ({_heldout_fraction:.1%}) for checkpoint "
                f"selection, {len(train_set)} left for training"
            )

    def _selection_dataset(benchmark_dataset):
        """Held-out split when enabled, otherwise the benchmark dataset."""
        return heldout_set if heldout_set is not None else benchmark_dataset

    def _gold(answer):
        """Scorers compare against the boxed value, not the whole derivation."""
        text = str(answer)
        if "\\boxed" not in text:
            return answer
        from rl.eval.parser_helper import last_boxed_only_string, remove_boxed

        try:
            return remove_boxed(last_boxed_only_string(text)) or answer
        except Exception:
            return answer

    _HELDOUT_GOLD_COLUMNS = {
        "CTDDataset": ("numbers", "target"),
        "SudokuDataset": ("solution",),
        "KodCodeDataset": ("solution", "test_list", "func_name_pars"),
        "MBPPDataset": ("solution", "test_list"),
        "HumanEvalDataset": ("solution", "test_list"),
        "MMLUDataset": ("answer", "choices"),
        "MMLUProDataset": ("answer", "choices"),
        "HellaSwagDataset": ("answer", "choices"),
        "ARCCDataset": ("answer", "choices"),
        "ARCEDataset": ("answer", "choices"),
        "GPQADataset": ("answer", "choices"),
    }

    def _heldout_item(benchmark_dataset, row, prompt, question):
        """Build the tuple the benchmark collate_fn expects from a training row."""
        name = type(benchmark_dataset).__name__
        if name == "CTDDataset":
            return prompt, question, ([int(n) for n in row["numbers"]], int(row["target"]))
        if name == "SudokuDataset":
            return prompt, question, row["solution"]
        if name == "KodCodeDataset":
            return prompt, question, row["solution"], row["test_list"], row["func_name_pars"]
        if name in ("MBPPDataset", "HumanEvalDataset"):
            return prompt, question, row["solution"], row["test_list"]
        if _HELDOUT_GOLD_COLUMNS.get(name) == ("answer", "choices"):
            return prompt, question, _gold(row["answer"]), row["choices"]
        return prompt, question, _gold(row["answer"])

    def _heldout_view(benchmark_dataset, rows):
        """Held-out rows wrapped in the benchmark class, or that class unchanged."""
        if rows is None or len(rows) == 0:
            if is_main_process():
                print(
                    f"[Split] {type(benchmark_dataset).__name__}: no held-out rows, "
                    f"evaluating on the benchmark set instead"
                )
            return benchmark_dataset
        name = type(benchmark_dataset).__name__
        needed = ("prompt",) + _HELDOUT_GOLD_COLUMNS.get(name, ("answer",))
        if not set(needed) <= set(rows.column_names):
            probe_ok = False
        else:
            step = max(1, len(rows) // 16)
            probe_ok = all(
                rows[i][column] is not None
                for i in range(0, len(rows), step)
                for column in needed
            )
        if not probe_ok:
            if is_main_process():
                print(
                    f"[Split] {name}: held-out rows are missing {list(needed)}, "
                    f"evaluating on the benchmark set instead"
                )
            return benchmark_dataset
        import numpy as _np

        base = type(benchmark_dataset)

        class _HeldOutView(base):
            def __init__(self):
                self.__dict__.update(benchmark_dataset.__dict__)
                self.dataset = rows
                sub = getattr(benchmark_dataset, "subsample", None)
                cap = 0 if sub is None else len(sub)
                self.subsample = _np.arange(
                    len(rows) if cap <= 0 else min(len(rows), cap)
                )

            def __getitem__(self, idx):
                row = rows[int(self.subsample[int(idx)])]
                messages = row["prompt"]
                prompt = self.tokenizer.apply_chat_template(
                    messages, add_generation_prompt=True, tokenize=False
                )
                if getattr(self, "add_reasoning", False):
                    prompt = prompt + "<reasoning>"
                return _heldout_item(benchmark_dataset, row, prompt, messages[-1]["content"])

        _HeldOutView.__name__ = base.__name__
        _HeldOutView.__qualname__ = base.__qualname__
        return _HeldOutView()

    def _selection_eval_dataset(benchmark_dataset):
        """Held-out split wrapped in the benchmark class, otherwise that class."""
        return _heldout_view(benchmark_dataset, heldout_set)

    def _domain_eval_dataset(benchmark_dataset, domain):
        """Per-domain slice of the held-out split, otherwise the benchmark class."""
        rows = heldout_set
        if rows is not None and "domain" in rows.column_names:
            rows = rows.filter(lambda row: row["domain"] == domain)
        return _heldout_view(benchmark_dataset, rows)

    # Set up device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 4 bit quantization configuration
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    try:
        import transformers.modeling_utils as _tmu

        _orig_caching_allocator_warmup = _tmu.caching_allocator_warmup

        def _safe_caching_allocator_warmup(model_to_load, *args, **kwargs):
            try:
                if getattr(model_to_load, "_tp_plan", None) is None:
                    # prefer setting an instance attribute to avoid changing
                    # class semantics for other models
                    model_to_load._tp_plan = []
            except Exception:
                # If we can't set it, fall through and let the original
                # function handle or raise a clearer error
                pass
            return _orig_caching_allocator_warmup(model_to_load, *args, **kwargs)

        _tmu.caching_allocator_warmup = _safe_caching_allocator_warmup
    except Exception:
        # If monkeypatching fails for any reason, continue without it and
        # allow the original error to surface (so the user can see the
        # underlying issue). This keeps behavior deterministic.
        pass

    # Load model and tokenizer - use SFT path if on top of SFT
    # Use AutoModelForCausalLM for models that register it (needed for LLaDA2-MoE
    # where AutoModel returns the base model without LM head). Fall back to
    # AutoModel only for models that don't register AutoModelForCausalLM (e.g. Dream).
    
    # Some HuggingFace repos may ship a minimal config.json without `model_type`,
    # which makes `AutoConfig.from_pretrained()` fail (e.g. diffusion-reasoning/LLaDA-8B-Instruct-SFT).
    # In that case we fall back to the generic PretrainedConfig loader to keep
    # the rest of the pipeline unchanged for all other models.
    from transformers import AutoConfig, PretrainedConfig

    from rl.hub_revisions import get_hub_revision, revision_from_model_config

    _revision = get_hub_revision(
        grpo_config.model_path,
        override=revision_from_model_config(model_config),
    )
    if is_main_process() and _revision:
        print(
            f"[Hub] model_path={grpo_config.model_path} revision={_revision} "
            f"(pinned; set HF_HUB_OFFLINE=1 to skip online Hub checks)"
        )

    try:
        _cfg = AutoConfig.from_pretrained(
            grpo_config.model_path, trust_remote_code=True, revision=_revision
        )
    except ValueError as e:
        if is_main_process():
            print(
                f"[WARN] AutoConfig failed for {grpo_config.model_path}: {e}\n"
                f"       Falling back to PretrainedConfig to read config.json."
            )
        _cfg = PretrainedConfig.from_pretrained(
            grpo_config.model_path, trust_remote_code=True, revision=_revision
        )

    _auto_map = getattr(_cfg, "auto_map", {}) or {}

    # LLaDA2-MoE models suffer severe quality degradation under 4-bit NF4
    # quantisation (the MoE gating layer loses too much precision, causing
    # many generation positions to collapse to token-0 = "!").  Disable
    # quantisation for these models and load in bf16 instead.
    _model_type = getattr(_cfg, "model_type", "")
    # MoE routing can lead to parameters being unused on some ranks for a given step.
    # Enable unused-parameter detection only for LLaDA2-MoE to keep other models unchanged.
    if _model_type == "llada2_moe":
        grpo_config.ddp_find_unused_parameters = True
    from rl.llada2_compat import _detect_rocm
    _is_rocm_early = _detect_rocm()
    # Opt-in bf16 load. The default path below quantises the policy to NF4.
    _force_bf16 = os.environ.get("BLOCKR1_DISABLE_4BIT", "").strip().lower() in {"1", "true", "yes"}
    if _force_bf16:
        _load_kwargs = dict(
            pretrained_model_name_or_path=grpo_config.model_path,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            revision=_revision,
        )
        print("[INFO] BLOCKR1_DISABLE_4BIT set - loading in bf16, 4-bit quantisation disabled")
    elif _model_type == "llada2_moe":
        _load_kwargs = dict(
            pretrained_model_name_or_path=grpo_config.model_path,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            revision=_revision,
        )
        print(
            f"[INFO] LLaDA2-MoE detected — loading in bf16 (4-bit quant disabled "
            f"to avoid MoE gating degradation)"
        )
    elif _model_type == "sdar":
        _load_kwargs = dict(
            pretrained_model_name_or_path=grpo_config.model_path,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            revision=_revision,
        )
        print(
            f"[INFO] SDAR detected — loading in bf16 (4-bit quant "
            f"disabled to avoid NF4 degradation)"
        )
    else:
        _load_kwargs = dict(
            pretrained_model_name_or_path=grpo_config.model_path,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            quantization_config=bnb_config,
            revision=_revision,
        )

    # Model loading logic:
    if "AutoModelForCausalLM" in _auto_map:
        model = AutoModelForCausalLM.from_pretrained(**_load_kwargs).to(device)
    else:
        model = AutoModel.from_pretrained(**_load_kwargs).to(device)

    tokenizer = AutoTokenizer.from_pretrained(
        grpo_config.model_path, trust_remote_code=True, revision=_revision
    )
    tokenizer.pad_token = tokenizer.eos_token
    model.config.use_cache = False

    from rl.trainers.train_utils import warm_start_peft_adapter

    model, _adapter_warm_started = warm_start_peft_adapter(
        model,
        getattr(grpo_config, "init_adapter_path", ""),
        device=device,
        logger=print if is_main_process() else None,
    )

    # Auto-detect and set mask_id.
    # Priority: tokenizer.mask_token_id -> model.config.mask_token_id
    #           -> model_type lookup (LLaDA2-mini: 156895, Dream: 151666) -> default 126336
    from rl.trainers.train_utils import get_mask_id as _get_mask_id

    grpo_config.mask_id = _get_mask_id(
        tokenizer=tokenizer, model=model, default=grpo_config.mask_id
    )
    print(
        f"Using mask_id: {grpo_config.mask_id} (model_type={getattr(model.config, 'model_type', 'unknown')})"
    )

    if str(getattr(grpo_config, "trainer_type", "") or "").lower().startswith("block_grpo_"):
        from rl.trainers.block_grpo_utils import (
            align_max_completion_length,
            build_candidate_token_seqs,
            max_prefix_tokens_from_seqs,
            parse_candidate_str,
            warn_if_candidates_not_single_token,
        )

        _bg_cands = parse_candidate_str(
            getattr(grpo_config, "block_grpo_block_size_candidates", "1,4,8,16,32,64")
        )
        _enc = warn_if_candidates_not_single_token(
            tokenizer, _bg_cands, main_process=is_main_process()
        )
        if not _enc:
            raise ValueError(
                "[Block-GRPO] No block-size candidates encode as exact decimal strings "
                "for this tokenizer. Adjust --block_grpo_block_size_candidates."
            )
        grpo_config.block_grpo_block_size_candidates = ",".join(str(x) for x in _enc)
        apply_block_grpo_prompt_suffixes(_enc)
        _seq_map = build_candidate_token_seqs(tokenizer, _enc)
        _max_prefix = max_prefix_tokens_from_seqs(_seq_map)

        old_mc = int(grpo_config.max_completion_length)
        new_mc = align_max_completion_length(
            old_mc, _enc, max_prefix_tokens=_max_prefix
        )
        if new_mc != old_mc and is_main_process():
            print(
                f"[Block-GRPO] Re-aligned max_completion_length {old_mc} -> {new_mc} "
                f"after tokenizer candidate filter {_enc}"
            )
        grpo_config.max_completion_length = new_mc
        from rl.trainers.block_grpo_utils import refresh_block_grpo_prompts_in_dataset

        train_set = refresh_block_grpo_prompts_in_dataset(train_set, _enc)
        if is_main_process():
            print(
                f"[Block-GRPO] Refreshed train-set prompts with encodable candidates {_enc}"
            )

    if str(getattr(grpo_config, "trainer_type", "") or "").lower().startswith("hiblock_"):
        from rl.trainers.hiblock_utils import (
            align_max_completion_length,
            build_candidate_token_seqs,
            estimate_max_prefix_tokens,
            max_prefix_tokens_from_seqs,
            parse_candidate_str,
            refresh_hiblock_prompts_in_dataset,
            set_active_hiblock_candidates,
            warn_if_candidates_not_single_token,
        )

        _hb_raw = parse_candidate_str(
            getattr(grpo_config, "hiblock_block_size_candidates", "1,4,8,16,32,64")
        )
        _enc = warn_if_candidates_not_single_token(
            tokenizer, _hb_raw, main_process=is_main_process()
        )
        if not _enc:
            raise ValueError(
                "[HiBlock] No block-size candidates encode as exact decimal strings "
                "for this tokenizer. Adjust --hiblock_block_size_candidates."
            )
        _seq_map = build_candidate_token_seqs(tokenizer, _enc)
        _max_prefix = max_prefix_tokens_from_seqs(_seq_map)
        _old_mc = int(grpo_config.max_completion_length)
        _body = max(1, _old_mc - estimate_max_prefix_tokens(_hb_raw))
        _new_mc = align_max_completion_length(
            _body + _max_prefix, _enc, max_prefix_tokens=_max_prefix
        )
        grpo_config.max_completion_length = _new_mc
        if _enc != _hb_raw:
            grpo_config.hiblock_block_size_candidates = ",".join(str(x) for x in _enc)
            set_active_hiblock_candidates(_enc)
            train_set = refresh_hiblock_prompts_in_dataset(train_set, _enc)
        if is_main_process():
            print(
                f"[HiBlock] Tokenizer candidates {_enc}, size-token prefix {_max_prefix}, "
                f"max_completion_length {_old_mc} -> {_new_mc}"
            )

    # Patch for Dream model: add prepare_inputs_for_generation if missing (required by PEFT)
    if not hasattr(model, "prepare_inputs_for_generation"):

        def prepare_inputs_for_generation(self, input_ids, **kwargs):
            return {"input_ids": input_ids, **kwargs}

        import types

        model.prepare_inputs_for_generation = types.MethodType(
            prepare_inputs_for_generation, model
        )
        print("Patched model with prepare_inputs_for_generation for PEFT compatibility")

    # ---------------------------------------------------------------------------
    # Patch for SDAR models:
    # All platforms:
    #   1. Disable HAS_FLASH_ATTN so the attention layers fall through to SDPA.
    #   2. Replace flash_rms_norm with standard PyTorch RMSNorm (the triton
    #      kernel from flash_attn produces garbage on ROCm; the standard impl
    #      is safe and correct everywhere).
    #   3. Inject an all-ones attention_mask when it is missing.
    # ROCm additionally:
    #   4. Patch SDARAttention.forward to expand a 2-D bool mask into a proper
    #      4-D mask before calling F.scaled_dot_product_attention (SDPA cannot
    #      broadcast a raw (B, S) mask to (B, H, S, S) on its own).
    # ---------------------------------------------------------------------------
    if "sdar" in getattr(model.config, "model_type", "").lower():
        import functools
        import sys

        from rl.llada2_compat import _detect_rocm
        _is_rocm = _detect_rocm()

        _inner_tmp = getattr(model, "model", model)
        _sdar_mod = sys.modules.get(_inner_tmp.__class__.__module__)
        if _sdar_mod:
            if hasattr(_sdar_mod, "HAS_FLASH_ATTN"):
                _sdar_mod.HAS_FLASH_ATTN = False

            _rms_cls = getattr(_sdar_mod, "SDARRMSNorm", None)
            if _rms_cls is not None:

                def _torch_rms_norm_forward(self, hidden_states):
                    input_dtype = hidden_states.dtype
                    hidden_states = hidden_states.to(torch.float32)
                    variance = hidden_states.pow(2).mean(-1, keepdim=True)
                    hidden_states = hidden_states * torch.rsqrt(
                        variance + self.variance_epsilon
                    )
                    return self.weight * hidden_states.to(input_dtype)

                _rms_cls.forward = _torch_rms_norm_forward

            print(
                "Replaced SDARRMSNorm with PyTorch RMSNorm, "
                "disabled HAS_FLASH_ATTN for SDAR"
            )

            if _is_rocm:
                _attn_cls = getattr(_sdar_mod, "SDARAttention", None)
                _apply_rotary = getattr(_sdar_mod, "apply_rotary_pos_emb", None)
                if _attn_cls is not None and _apply_rotary is not None:

                    def _rocm_attn_forward(
                        self,
                        hidden_states,
                        position_embeddings,
                        attention_mask=None,
                        past_key_value=None,
                        cache_position=None,
                        **kwargs,
                    ):
                        input_shape = hidden_states.shape[:-1]
                        bsz, q_len = input_shape
                        hidden_shape = (*input_shape, -1, self.head_dim)

                        query_states = self.q_norm(
                            self.q_proj(hidden_states).view(hidden_shape)
                        ).transpose(1, 2)
                        key_states = self.k_norm(
                            self.k_proj(hidden_states).view(hidden_shape)
                        ).transpose(1, 2)
                        value_states = (
                            self.v_proj(hidden_states)
                            .view(hidden_shape)
                            .transpose(1, 2)
                        )

                        cos, sin = position_embeddings
                        query_states, key_states = _apply_rotary(
                            query_states, key_states, cos, sin
                        )

                        if past_key_value is not None and kwargs.get("store_kv", False):
                            key_states, value_states = past_key_value.update(
                                key_states, value_states, self.layer_idx
                            )
                        elif (
                            past_key_value is not None
                            and not kwargs.get("store_kv", False)
                            and len(past_key_value) > self.layer_idx
                        ):
                            pk, pv = past_key_value[self.layer_idx]
                            key_states = torch.cat([pk, key_states], dim=-2)
                            value_states = torch.cat([pv, value_states], dim=-2)

                        n_rep = self.num_key_value_groups
                        if n_rep > 1:
                            key_states = (
                                key_states[:, :, None, :, :]
                                .expand(-1, -1, n_rep, -1, -1)
                                .reshape(
                                    bsz,
                                    self.num_attention_heads,
                                    key_states.shape[-2],
                                    self.head_dim,
                                )
                            )
                            value_states = (
                                value_states[:, :, None, :, :]
                                .expand(-1, -1, n_rep, -1, -1)
                                .reshape(
                                    bsz,
                                    self.num_attention_heads,
                                    value_states.shape[-2],
                                    self.head_dim,
                                )
                            )

                        attn_mask = None
                        if attention_mask is not None:
                            k_len = key_states.shape[-2]
                            am = attention_mask
                            if am.dim() == 2:
                                am = am[:, None, None, :k_len]
                            elif am.dim() == 4:
                                am = am[:, :, :, :k_len]
                            if am.dtype == torch.bool:
                                fmin = torch.finfo(query_states.dtype).min
                                z = torch.zeros(
                                    (),
                                    dtype=query_states.dtype,
                                    device=am.device,
                                )
                                ni = torch.full(
                                    (),
                                    fmin,
                                    dtype=query_states.dtype,
                                    device=am.device,
                                )
                                attn_mask = torch.where(am, z, ni)
                            else:
                                attn_mask = am.to(query_states.dtype)

                        attn_output = torch.nn.functional.scaled_dot_product_attention(
                            query=query_states,
                            key=key_states,
                            value=value_states,
                            attn_mask=attn_mask,
                            is_causal=False,
                            scale=self.scaling,
                        )
                        attn_output = attn_output.transpose(1, 2).contiguous()
                        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
                        attn_output = self.o_proj(attn_output)
                        return attn_output, None

                    _attn_cls.forward = _rocm_attn_forward

                print("Applied ROCm attention patch for SDAR")

        _inner = getattr(model, "model", model)
        _inner_cls = _inner.__class__
        _orig_inner_fwd = _inner_cls.forward
        _sdar_bl = _training_attn_block_length(grpo_config)

        @functools.wraps(_orig_inner_fwd)
        def _sdar_inner_forward(self, input_ids=None, attention_mask=None, **kwargs):
            if attention_mask is None and input_ids is not None:
                batch_size, seq_len = input_ids.shape[:2]
                device = input_ids.device
                bl = int(getattr(self, "_sdar_eval_block_length", _sdar_bl))
                num_blocks = (seq_len + bl - 1) // bl
                bm = torch.tril(torch.ones(num_blocks, num_blocks, device=device))
                attention_mask = (
                    bm.repeat_interleave(bl, dim=0)[:seq_len, :]
                    .repeat_interleave(bl, dim=1)[:, :seq_len]
                    .unsqueeze(0)
                    .unsqueeze(0)
                    .expand(batch_size, -1, -1, -1)
                )
            return _orig_inner_fwd(
                self, input_ids=input_ids, attention_mask=attention_mask, **kwargs
            )

        _inner._sdar_eval_block_length = int(_sdar_bl)
        _inner_cls.forward = _sdar_inner_forward
        print(
            f"Patched SDAR inner model with block-causal attention "
            f"(default block_length={_sdar_bl}; dynamic via set_sdar_eval_block_length)"
        )

        # Disable fuse_cross_entropy: when True the model returns logits=None
        # during training mode, but the RL trainer needs logits for generation.
        if getattr(model.config, "fuse_cross_entropy", False):
            model.config.fuse_cross_entropy = False
            print(
                "Disabled fuse_cross_entropy for SDAR (RL trainer needs logits during generation)"
            )

    # LLaDA2-MoE: block-causal attention when attention_mask is None.
    # Use shared patch so set_llada2_eval_block_length() tracks phase-1/phase-2 sizes.
    if getattr(model.config, "model_type", "") == "llada2_moe":
        from rl.llada2_compat import patch_llada2_block_causal_attention

        _llada2_block_length = _training_attn_block_length(grpo_config)
        patch_llada2_block_causal_attention(model, _llada2_block_length)
        print(
            f"Patched LLaDA2-MoE inner model with block-causal attention "
            f"(default block_length={_llada2_block_length}; "
            f"dynamic via set_llada2_eval_block_length)"
        )

    # if grpo_config.trainer_type == "b1_wll":
    #     # Ensure the special token "\\block" exists in the tokenizer. If not, add it and resize the model embeddings.
    #     token_str = "\\block"
    #     block_id = None

    #     try:
    #         # add_special_tokens returns the number of tokens added (>=0)
    #         tokenizer.add_special_tokens({"additional_special_tokens": [token_str]})
    #         # resize model embeddings to include the new token
    #         try:
    #             model.resize_token_embeddings(len(tokenizer))
    #         except Exception:
    #             # Some model wrappers may not expose resize_token_embeddings; ignore
    #             pass
    #         # read back id
    #         try:
    #             res = tokenizer.convert_tokens_to_ids([token_str])
    #             block_id = res[0] if isinstance(res, (list, tuple)) else res
    #         except Exception:
    #             block_id = getattr(grpo_config, "mask_id", None)
    #         print(f"Added special token {token_str} with id {block_id}")
    #         tokenizer.block_token = token_str
    #         # 126349
    #         tokenizer.block_token_id = block_id
    #     except Exception as e:
    #         # Fallback: use mask_id from config if available
    #         block_id = getattr(grpo_config, "mask_id", None)
    #         print(
    #             f"Could not add special token {token_str} due to {e}; falling back to mask_id={block_id}"
    #         )

    _eval_kwargs = build_eval_dataset_kwargs(
        grpo_config.dataset,
        seed=grpo_config.seed,
        for_training=True,
        trainer_type=grpo_config.trainer_type,
    )

    val_dataset = DATASET_MAP[grpo_config.dataset](tokenizer, **_eval_kwargs)

    # Configure LoRA for parameter-efficient fine-tuning
    peft_config = None if _adapter_warm_started else LoraConfig(
        r=model_config.lora_r,
        lora_alpha=model_config.lora_alpha,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "up_proj",
            "down_proj",
            "gate_proj",
        ],
        task_type="CAUSAL_LM",
        lora_dropout=model_config.lora_dropout,
    )
    # Compatibility patch: some versions of transformers call
    # Trainer._get_train_sampler(train_dataset) while older TRL's
    # GRPOTrainer defines _get_train_sampler(self) without the dataset
    # argument. If that's the case, wrap the original method so it
    # accepts the extra parameter and forwards to the implementation.
    try:
        import trl.trainer.grpo_trainer as _grpo_mod

        orig = getattr(_grpo_mod.GRPOTrainer, "_get_train_sampler", None)

        if orig is not None:

            def _wrapped_get_train_sampler(self, train_dataset=None):
                # The original implementation may only expect (self,), so
                # call it accordingly. If it already accepts train_dataset,
                # Python will bind it fine when orig is the function object
                try:
                    return orig(self, train_dataset)
                except TypeError:
                    # Fallback to calling without the extra argument
                    return orig(self)

            _grpo_mod.GRPOTrainer._get_train_sampler = _wrapped_get_train_sampler
    except Exception:
        # If monkeypatching fails, let the error surface later so the
        # user can see the underlying incompatibility.
        pass
    if is_main_process():
        print("Trainer type is: ", grpo_config.trainer_type)

    # Initialize and run trainer
    tt = str(getattr(grpo_config, "trainer_type", "") or "").lower()

    # ------------------------------------------------------------------
    # Block-GRPO: dLLM predicts block size (1-token prefix + body generation)
    # trainer_type: block_grpo_<base_algo>
    # ------------------------------------------------------------------
    if tt.startswith("block_grpo_"):
        base_algo = tt.replace("block_grpo_", "", 1).strip()
        grpo_config.use_block_grpo = True
        set_trainer_type("block_grpo")

        if base_algo in ("just_grpo", "b1_just_grpo") and getattr(grpo_config, "beta", 0.0) != 0.0:
            raise ValueError(
                "block_grpo_just_grpo requires beta=0 (no KL / reference policy). "
                "Pass --beta 0 or set beta: 0 in rl/train.yaml."
            )

        BlockGRPOTrainerClass = get_block_grpo_trainer(base_algo)
        _bg_cands = getattr(grpo_config, "block_grpo_block_size_candidates", "1,4,8,16,32,64")

        eval_doms_raw = getattr(grpo_config, "block_grpo_eval_domains", None)
        single_eval_dom = getattr(grpo_config, "block_grpo_single_domain", None)
        if not eval_doms_raw:
            if single_eval_dom:
                eval_doms_raw = str(single_eval_dom)
            else:
                train_doms_raw = getattr(grpo_config, "block_grpo_domains", None)
                if train_doms_raw and len(
                    [d for d in str(train_doms_raw).split(",") if d.strip()]
                ) > 1:
                    eval_doms_raw = train_doms_raw
        if eval_doms_raw:
            block_grpo_eval_domains = [
                d.strip() for d in str(eval_doms_raw).split(",") if d.strip()
            ]
        else:
            block_grpo_eval_domains = [grpo_config.dataset]

        from rl.trainers.block_grpo_utils import (
            block_grpo_eval_dataset_kwargs,
            build_candidate_token_seqs,
            estimate_max_prefix_tokens,
            filter_block_candidates,
            filter_well_encoded_candidates,
            max_prefix_tokens_from_seqs,
            parse_candidate_str as _bg_parse_cands,
        )

        _bg_raw = _bg_parse_cands(_bg_cands)
        _max_prefix = estimate_max_prefix_tokens(_bg_raw)
        _body_len = max(1, int(grpo_config.max_completion_length) - _max_prefix)
        _bg_enc_list = filter_well_encoded_candidates(
            tokenizer,
            filter_block_candidates(_bg_raw, _body_len),
        ) or _bg_raw
        _seq_map = build_candidate_token_seqs(tokenizer, _bg_enc_list)
        if _seq_map:
            _max_prefix = max_prefix_tokens_from_seqs(_seq_map)
            _body_len = max(1, int(grpo_config.max_completion_length) - _max_prefix)
        block_grpo_eval_callbacks = []
        for ed in block_grpo_eval_domains:
            if ed not in DATASET_MAP:
                if is_main_process():
                    print(f"[Block-GRPO] Skip eval domain (no DATASET_MAP): {ed!r}")
                continue
            _ed_kw = build_eval_dataset_kwargs(
                ed,
                seed=grpo_config.seed,
                for_training=True,
                trainer_type=grpo_config.trainer_type,
            )
            _ed_kw.update(block_grpo_eval_dataset_kwargs(ed, _bg_enc_list))
            ed_val = DATASET_MAP[ed](tokenizer, **_ed_kw)
            block_grpo_eval_callbacks.append(
                block_grpo_per_domain_eval_callback(
                    ed,
                    eval_dataset=_domain_eval_dataset(ed_val, ed),
                    tokenizer=tokenizer,
                    gen_length=grpo_config.max_completion_length,
                    temperature=0.0,
                    steps=grpo_config.diffusion_steps,
                    fallback_block_length=grpo_config.block_length,
                    infer_fallback_block_size=getattr(
                        grpo_config, "block_grpo_infer_fallback_block_size", 8
                    ),
                    batch_size=grpo_config.per_device_eval_batch_size,
                    block_size_candidates=grpo_config.block_grpo_block_size_candidates,
                )
            )
        if block_grpo_eval_callbacks:
            val_dataset = block_grpo_eval_callbacks[0].eval_dataset
            if is_main_process():
                print(f"[Block-GRPO] Eval domains: {block_grpo_eval_domains}")
        else:
            _ed_kw = build_eval_dataset_kwargs(
                grpo_config.dataset,
                seed=grpo_config.seed,
                for_training=True,
                trainer_type=grpo_config.trainer_type,
            )
            _ed_kw.update(block_grpo_eval_dataset_kwargs(grpo_config.dataset, _bg_enc_list))
            val_dataset = DATASET_MAP[grpo_config.dataset](tokenizer, **_ed_kw)
            block_grpo_eval_callbacks = [
                BlockGRPOPredictEvalCallback(
                    _selection_eval_dataset(val_dataset),
                    tokenizer=tokenizer,
                    gen_length=grpo_config.max_completion_length,
                    temperature=0.0,
                    steps=grpo_config.diffusion_steps,
                    fallback_block_length=grpo_config.block_length,
                    infer_fallback_block_size=getattr(
                        grpo_config, "block_grpo_infer_fallback_block_size", 8
                    ),
                    batch_size=grpo_config.per_device_eval_batch_size,
                    block_size_candidates=grpo_config.block_grpo_block_size_candidates,
                )
            ]

        trainer = BlockGRPOTrainerClass(
            args=grpo_config,
            model=model,
            processing_class=tokenizer,
            peft_config=peft_config,
            reward_funcs=reward_functions,
            train_dataset=train_set,
            eval_dataset=_selection_dataset(val_dataset),
            callbacks=block_grpo_eval_callbacks,
        )

    # ------------------------------------------------------------------
    # HiBlock: the model predicts a block size before generating the body
    # trainer_type: hiblock_<base_algo>
    # ------------------------------------------------------------------
    elif tt.startswith("hiblock_"):
        base_algo = tt.replace("hiblock_", "", 1).strip()
        grpo_config.use_hiblock = True
        set_trainer_type("hiblock")

        if base_algo in ("just_grpo", "b1_just_grpo") and getattr(grpo_config, "beta", 0.0) != 0.0:
            raise ValueError(
                "hiblock_just_grpo requires beta=0 (no KL / reference policy). "
                "Pass --beta 0 or set beta: 0 in rl/train.yaml."
            )

        HiBlockTrainerClass = get_hiblock_trainer(base_algo)
        hiblock_eval_domains = [
            d.strip()
            for d in str(getattr(grpo_config, "hiblock_eval_domains", "") or "").split(",")
            if d.strip()
        ] or [grpo_config.dataset]
        hiblock_eval_callbacks = []
        for ed in hiblock_eval_domains:
            if ed not in DATASET_MAP:
                if is_main_process():
                    print(f"[HiBlock] Skip eval domain (no DATASET_MAP): {ed!r}")
                continue
            ed_val = DATASET_MAP[ed](
                tokenizer,
                **build_eval_dataset_kwargs(
                    ed,
                    seed=grpo_config.seed,
                    for_training=True,
                    trainer_type=grpo_config.trainer_type,
                ),
            )
            hiblock_eval_callbacks.append(
                block_grpo_per_domain_eval_callback(
                    ed,
                    eval_dataset=_domain_eval_dataset(ed_val, ed),
                    tokenizer=tokenizer,
                    gen_length=grpo_config.max_completion_length,
                    temperature=0.0,
                    steps=grpo_config.diffusion_steps,
                    fallback_block_length=grpo_config.block_length,
                    infer_fallback_block_size=getattr(
                        grpo_config, "hiblock_infer_fallback_block_size", 8
                    ),
                    batch_size=grpo_config.per_device_eval_batch_size,
                    block_size_candidates=grpo_config.hiblock_block_size_candidates,
                )
            )
        if is_main_process():
            print(f"[HiBlock] Eval domains: {hiblock_eval_domains}")

        trainer = HiBlockTrainerClass(
            args=grpo_config,
            model=model,
            processing_class=tokenizer,
            peft_config=peft_config,
            reward_funcs=reward_functions,
            train_dataset=train_set,
            eval_dataset=_selection_dataset(val_dataset),
            callbacks=hiblock_eval_callbacks,
        )

    # ------------------------------------------------------------------
    # Block-Memory: external learnable memory bank (former Block-GRPO)
    # trainer_type: block_memory_<base_algo>
    # ------------------------------------------------------------------
    elif tt.startswith("block_memory_"):
        base_algo = tt.replace("block_memory_", "", 1).strip()
        grpo_config.use_block_memory = True
        set_trainer_type(base_algo)

        if base_algo in ("just_grpo", "b1_just_grpo") and getattr(grpo_config, "beta", 0.0) != 0.0:
            raise ValueError(
                "block_memory_just_grpo requires beta=0 (no KL / reference policy). "
                "Pass --beta 0 or set beta: 0 in rl/train.yaml."
            )

        BlockMemoryTrainerClass = get_block_memory_trainer(base_algo)

        eval_doms_raw = getattr(grpo_config, "block_grpo_eval_domains", None)
        if not eval_doms_raw:
            train_doms_raw = (
                getattr(grpo_config, "block_memory_domains", None)
                or getattr(grpo_config, "block_grpo_domains", None)
            )
            if train_doms_raw and len([d for d in str(train_doms_raw).split(",") if d.strip()]) > 1:
                eval_doms_raw = train_doms_raw
        if eval_doms_raw:
            block_memory_eval_domains = [
                d.strip() for d in str(eval_doms_raw).split(",") if d.strip()
            ]
        else:
            block_memory_eval_domains = [grpo_config.dataset]

        block_memory_eval_callbacks = []
        for ed in block_memory_eval_domains:
            if ed not in DATASET_MAP:
                if is_main_process():
                    print(f"[Block-Memory] Skip eval domain (no DATASET_MAP): {ed!r}")
                continue
            ed_val = DATASET_MAP[ed](
                tokenizer,
                **build_eval_dataset_kwargs(
                    ed,
                    seed=grpo_config.seed,
                    for_training=True,
                    trainer_type=grpo_config.trainer_type,
                ),
            )
            block_memory_eval_callbacks.append(
                block_memory_per_domain_eval_callback(
                    ed,
                    eval_dataset=_domain_eval_dataset(ed_val, ed),
                    tokenizer=tokenizer,
                    gen_length=grpo_config.max_completion_length,
                    temperature=0.0,
                    steps=grpo_config.diffusion_steps,
                    fallback_block_length=grpo_config.block_length,
                    batch_size=grpo_config.per_device_eval_batch_size,
                )
            )
        if block_memory_eval_callbacks:
            val_dataset = block_memory_eval_callbacks[0].eval_dataset
            if is_main_process():
                print(f"[Block-Memory] Eval domains: {block_memory_eval_domains}")
        else:
            val_dataset = DATASET_MAP[grpo_config.dataset](
                tokenizer,
                **build_eval_dataset_kwargs(
                    grpo_config.dataset,
                    seed=grpo_config.seed,
                    for_training=True,
                    trainer_type=grpo_config.trainer_type,
                ),
            )
            block_memory_eval_callbacks = [
                BlockMemoryAccuracyEvalCallback(
                    _selection_eval_dataset(val_dataset),
                    tokenizer=tokenizer,
                    gen_length=grpo_config.max_completion_length,
                    temperature=0.0,
                    steps=grpo_config.diffusion_steps,
                    fallback_block_length=grpo_config.block_length,
                    batch_size=grpo_config.per_device_eval_batch_size,
                )
            ]

        from transformers import TrainerCallback
        import json as _json

        class BlockMemorySaveCallback(TrainerCallback):
            def __init__(self, trainer_ref):
                self.trainer_ref = trainer_ref

            def on_save(self, args, state, control, **kwargs):
                if not is_main_process():
                    return
                save_ok = bool(
                    getattr(args, "block_memory_save_memory", True)
                    and getattr(args, "block_grpo_save_memory", True)
                )
                if not save_ok:
                    return
                t = self.trainer_ref
                if t is None or getattr(t, "block_memory_bank", None) is None:
                    return
                ckpt_dir = os.path.join(args.output_dir, f"checkpoint-{state.global_step}")
                os.makedirs(ckpt_dir, exist_ok=True)
                payload = t.block_memory_state_dict()
                if payload is None:
                    return
                for root in (ckpt_dir, args.output_dir):
                    with open(os.path.join(root, "block_memory_bank.json"), "w") as f:
                        _json.dump(payload, f, indent=2)
                print(f"[Block-Memory] Saved block_memory_bank.json at step {state.global_step}")

        trainer = BlockMemoryTrainerClass(
            args=grpo_config,
            model=model,
            processing_class=tokenizer,
            peft_config=peft_config,
            reward_funcs=reward_functions,
            train_dataset=train_set,
            eval_dataset=_selection_dataset(val_dataset),
            callbacks=block_memory_eval_callbacks,
        )
        trainer.add_callback(BlockMemorySaveCallback(trainer))

    elif grpo_config.trainer_type == "wd1" or grpo_config.trainer_type == "b1_wll":
        # NSR + PSR + d1 objective = wd1's RevGRPO trainer with negative reference samples
        trainer = RevDiffuGRPOTrainer(
            args=grpo_config,
            model=model,
            processing_class=tokenizer,
            peft_config=peft_config,
            reward_funcs=reward_functions,
            train_dataset=train_set,
            eval_dataset=_selection_dataset(val_dataset),
            callbacks=[
                AccuracyEvalCallback(
                    _selection_eval_dataset(val_dataset),
                    tokenizer=tokenizer,
                    gen_length=grpo_config.max_completion_length,
                    temperature=0.0,
                    steps=grpo_config.diffusion_steps,
                    block_length=grpo_config.block_length,
                    batch_size=grpo_config.per_device_eval_batch_size,
                )
            ],
        )
    elif grpo_config.trainer_type == "wd1_pos":
        trainer = RevPSRDiffuGRPOTrainer(
            args=grpo_config,
            model=model,
            processing_class=tokenizer,
            peft_config=peft_config,
            reward_funcs=reward_functions,
            train_dataset=train_set,
            eval_dataset=_selection_dataset(val_dataset),
            callbacks=[
                AccuracyEvalCallback(
                    _selection_eval_dataset(val_dataset),
                    tokenizer=tokenizer,
                    gen_length=grpo_config.max_completion_length,
                    temperature=0.0,
                    steps=grpo_config.diffusion_steps,
                    block_length=grpo_config.block_length,
                    batch_size=grpo_config.per_device_eval_batch_size,
                )
            ],
        )
    elif grpo_config.trainer_type == "d1" or grpo_config.trainer_type == "b1_d1":
        trainer = DiffuGRPOTrainer(
            args=grpo_config,
            model=model,
            processing_class=tokenizer,
            peft_config=peft_config,
            reward_funcs=reward_functions,
            train_dataset=train_set,
            eval_dataset=_selection_dataset(val_dataset),
            callbacks=[
                AccuracyEvalCallback(
                    _selection_eval_dataset(val_dataset),
                    tokenizer=tokenizer,
                    gen_length=grpo_config.max_completion_length,
                    temperature=0.0,
                    steps=grpo_config.diffusion_steps,
                    block_length=grpo_config.block_length,
                    batch_size=grpo_config.per_device_eval_batch_size,
                )
            ],
        )
    elif grpo_config.trainer_type in ("d2", "b1_d2"):
        trainer = D2GRPOTrainer(
            args=grpo_config,
            model=model,
            processing_class=tokenizer,
            peft_config=peft_config,
            reward_funcs=reward_functions,
            train_dataset=train_set,
            eval_dataset=_selection_dataset(val_dataset),
            callbacks=[
                AccuracyEvalCallback(
                    _selection_eval_dataset(val_dataset),
                    tokenizer=tokenizer,
                    gen_length=grpo_config.max_completion_length,
                    temperature=0.0,
                    steps=grpo_config.diffusion_steps,
                    block_length=grpo_config.block_length,
                    batch_size=grpo_config.per_device_eval_batch_size,
                )
            ],
        )
    elif grpo_config.trainer_type == "stable_drl" or grpo_config.trainer_type == "b1_stable_drl":
        trainer = StableDRLTrainer(
            args=grpo_config,
            model=model,
            processing_class=tokenizer,
            peft_config=peft_config,
            reward_funcs=reward_functions,
            train_dataset=train_set,
            eval_dataset=_selection_dataset(val_dataset),
            callbacks=[
                AccuracyEvalCallback(
                    _selection_eval_dataset(val_dataset),
                    tokenizer=tokenizer,
                    gen_length=grpo_config.max_completion_length,
                    temperature=0.0,
                    steps=grpo_config.diffusion_steps,
                    block_length=grpo_config.block_length,
                    batch_size=grpo_config.per_device_eval_batch_size,
                )
            ],
        )
    elif grpo_config.trainer_type in ("opsd", "b1_opsd"):
        trainer = OPSDTrainer(
            args=grpo_config,
            model=model,
            processing_class=tokenizer,
            peft_config=peft_config,
            reward_funcs=reward_functions,
            train_dataset=train_set,
            eval_dataset=_selection_dataset(val_dataset),
            callbacks=[
                AccuracyEvalCallback(
                    _selection_eval_dataset(val_dataset),
                    tokenizer=tokenizer,
                    gen_length=grpo_config.max_completion_length,
                    temperature=0.0,
                    steps=grpo_config.diffusion_steps,
                    block_length=grpo_config.block_length,
                    batch_size=grpo_config.per_device_eval_batch_size,
                )
            ],
        )
    elif grpo_config.trainer_type in ("gdsd", "b1_gdsd"):
        trainer = GDSDTrainer(
            args=grpo_config,
            model=model,
            processing_class=tokenizer,
            peft_config=peft_config,
            reward_funcs=reward_functions,
            train_dataset=train_set,
            eval_dataset=_selection_dataset(val_dataset),
            callbacks=[
                AccuracyEvalCallback(
                    _selection_eval_dataset(val_dataset),
                    tokenizer=tokenizer,
                    gen_length=grpo_config.max_completion_length,
                    temperature=0.0,
                    steps=grpo_config.diffusion_steps,
                    block_length=grpo_config.block_length,
                    batch_size=grpo_config.per_device_eval_batch_size,
                )
            ],
        )
    elif grpo_config.trainer_type == "wd1_ref":
        # add reference policy regularisation for
        trainer = RevDiffuRefPolGRPOTrainer(
            args=grpo_config,
            model=model,
            processing_class=tokenizer,
            peft_config=peft_config,
            reward_funcs=reward_functions,
            train_dataset=train_set,
            eval_dataset=_selection_dataset(val_dataset),
            callbacks=[
                AccuracyEvalCallback(
                    _selection_eval_dataset(val_dataset),
                    tokenizer=tokenizer,
                    gen_length=grpo_config.max_completion_length,
                    temperature=0.0,
                    steps=grpo_config.diffusion_steps,
                    block_length=grpo_config.block_length,
                    batch_size=grpo_config.per_device_eval_batch_size,
                )
            ],
        )
    elif grpo_config.trainer_type == "gdpo" or grpo_config.trainer_type == "b1_gdpo":
        trainer = GDPOTrainer(
            args=grpo_config,
            model=model,
            processing_class=tokenizer,
            peft_config=peft_config,
            reward_funcs=reward_functions,
            train_dataset=train_set,
            eval_dataset=_selection_dataset(val_dataset),
            callbacks=[
                AccuracyEvalCallback(
                    _selection_eval_dataset(val_dataset),
                    tokenizer=tokenizer,
                    gen_length=grpo_config.max_completion_length,
                    temperature=0.0,
                    steps=grpo_config.diffusion_steps,
                    block_length=grpo_config.block_length,
                    batch_size=grpo_config.per_device_eval_batch_size,
                )
            ],
        )
    elif grpo_config.trainer_type == "mdpo" or grpo_config.trainer_type == "b1_mdpo":
        trainer = MDPOTrainer(
            args=grpo_config,
            model=model,
            processing_class=tokenizer,
            peft_config=peft_config,
            reward_funcs=reward_functions,
            train_dataset=train_set,
            eval_dataset=_selection_dataset(val_dataset),
            callbacks=[
                AccuracyEvalCallback(
                    _selection_eval_dataset(val_dataset),
                    tokenizer=tokenizer,
                    gen_length=grpo_config.max_completion_length,
                    temperature=0.0,
                    steps=grpo_config.diffusion_steps,
                    block_length=grpo_config.block_length,
                    batch_size=grpo_config.per_device_eval_batch_size,
                )
            ],
        )
    elif grpo_config.trainer_type == "espo" or grpo_config.trainer_type == "b1_espo":
        trainer = ESPOTrainer(
            args=grpo_config,
            model=model,
            processing_class=tokenizer,
            peft_config=peft_config,
            reward_funcs=reward_functions,
            train_dataset=train_set,
            eval_dataset=_selection_dataset(val_dataset),
            callbacks=[
                AccuracyEvalCallback(
                    _selection_eval_dataset(val_dataset),
                    tokenizer=tokenizer,
                    gen_length=grpo_config.max_completion_length,
                    temperature=0.0,
                    steps=grpo_config.diffusion_steps,
                    block_length=grpo_config.block_length,
                    batch_size=grpo_config.per_device_eval_batch_size,
                )
            ],
        )
    elif grpo_config.trainer_type in ("just_grpo", "b1_just_grpo"):
        if grpo_config.beta != 0.0:
            raise ValueError(
                "just_grpo requires beta=0 (no KL / reference policy). "
                "Pass --beta 0 or set beta: 0 in rl/train.yaml."
            )
        trainer = JustGRPOTrainer(
            args=grpo_config,
            model=model,
            processing_class=tokenizer,
            peft_config=peft_config,
            reward_funcs=reward_functions,
            train_dataset=train_set,
            eval_dataset=_selection_dataset(val_dataset),
            callbacks=[
                AccuracyEvalCallback(
                    _selection_eval_dataset(val_dataset),
                    tokenizer=tokenizer,
                    gen_length=grpo_config.max_completion_length,
                    temperature=0.0,
                    steps=grpo_config.diffusion_steps,
                    block_length=grpo_config.block_length,
                    batch_size=grpo_config.per_device_eval_batch_size,
                )
            ],
        )
    else:
        raise Exception("Not know trainer type")

    if cld_is_active(grpo_config):
        from rl.trainers.cld_trainer import enable_cld_on_trainer

        trainer = enable_cld_on_trainer(trainer)
        if bool(getattr(grpo_config, "cld_kendall_only", False)):
            from rl.trainers.cld_trainer import run_cld_kendall_only

            run_cld_kendall_only(trainer, grpo_config)
            return

    if is_main_process():
        wandb.init(project=grpo_config.wandb_project, name=grpo_config.run_name)
        from rl.trainers.wandb_utils import ensure_wandb_step_axis

        ensure_wandb_step_axis()

    # # Add FLOPs profiler callback
    # trainer.add_callback(FlopsProfilerCallback())

    # To _inner_training_loop() in GRPOTrainer
    # 1. prepare input 2. forward 3. compute rewards 4. compute loss 5. backward 6. optimizer step 7. evaluate
    trainer.train()


if __name__ == "__main__":
    parser = TrlParser((DiffuGRPOConfig, ModelConfig))
    grpo_config, model_config = parser.parse_args_and_config()
    grpo_config.remove_unused_columns = False
    grpo_config.label_names = ["completion_ids"]
    main(grpo_config=grpo_config, model_config=model_config)
