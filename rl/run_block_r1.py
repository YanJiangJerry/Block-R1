"""
Block-R1 multi-domain training: same RL trainers as ``run_multi_train`` (``r1_*``),
but the training set is an offline ``train.jsonl`` from ``build_block_r1``, and each
sample uses its own ``br1_best_block_size`` for generation (no bandit).

Intentional differences vs ``run_multi_train`` (besides data source and per-row block size):

- No R1 bandit / DSCB prototypes: ``block_size_controller=None`` (eval callbacks use
  ``fallback_block_length`` only).
- No ``countdown``/``sudoku`` train trimming (R1 drops last 500) or ``mbpp`` slice; rows
  are exactly those in ``build_block_r1`` indexed by manifest ``orig_idx`` into the
  same loaders as R1.

Label columns: ``build_block_r1`` copies full loader rows (``_train_row_to_record``), so
``answer`` / ``target``+``numbers`` / ``puzzle``+``solution`` / ``test_list`` etc. match
``create_multi_domain_dataset``.

Usage:
  accelerate launch rl/run_block_r1.py --config rl/train.yaml \\
    --model_path ... --trainer_type block_r1_stable_drl --use_r1 true \\
    --block_r1_train_jsonl path/to/train.jsonl \\
    [--r1_domains gsm8k,math,...]   # optional; default = domains present in JSONL
"""

import os
import warnings
import logging

os.environ.setdefault("PYTHONWARNINGS", "ignore")
warnings.simplefilter("ignore")
warnings.filterwarnings("ignore")


def _noop(*_args, **_kwargs):
    return


warnings.showwarning = _noop
warnings.warn = _noop
logging.basicConfig(level=logging.ERROR)
logging.getLogger().setLevel(logging.ERROR)
for _name in ["transformers", "torch", "pydantic", "torch.distributed.run", "accelerate"]:
    try:
        logging.getLogger(_name).setLevel(logging.ERROR)
    except Exception:
        pass

import json

import torch
import wandb
from peft import LoraConfig
from transformers import (
    AutoModel,
    AutoModelForCausalLM,
    AutoConfig,
    AutoTokenizer,
    BitsAndBytesConfig,
    PretrainedConfig,
)
from trl import ModelConfig, TrlParser

import rl.run_multi_train as rmt
try:
    from data_utils import set_random_seed, set_trainer_type  # type: ignore
except ModuleNotFoundError:
    from rl.data_utils import set_random_seed, set_trainer_type
from rl.trainers.block_r1_trainer import (
    infer_block_r1_domains,
    load_block_r1_train_jsonl,
    validate_block_r1_reward_schema,
)
from rl.trainers.diffu_grpo_config import DiffuGRPOConfig


def _balance_domains_min_count(train_set, *, seed: int):
    """
    Subsample each domain to the same size (min count), using the current dataset order.
    Assumes train_set has a 'domain' column and was already shuffled.
    """
    from collections import defaultdict, Counter

    domains = list(train_set["domain"])
    idx_by_dom = defaultdict(list)
    for i, d in enumerate(domains):
        idx_by_dom[str(d)].append(i)

    counts = Counter({d: len(idxs) for d, idxs in idx_by_dom.items()})
    if not counts:
        return train_set, {"balanced": False, "reason": "no_domains", "counts": {}}

    target = min(counts.values())
    if target <= 0:
        return train_set, {"balanced": False, "reason": "empty_domain", "counts": dict(counts)}

    keep = []
    for d, idxs in idx_by_dom.items():
        keep.extend(idxs[:target])

    keep.sort()
    out = train_set.select(keep).shuffle(seed=seed)
    return out, {"balanced": True, "target_per_domain": target, "counts_before": dict(counts)}


def _training_attn_block_length(grpo_config) -> int:
    """Block size used by SDAR/LLaDA2 attention patches during training forwards."""
    tt = str(getattr(grpo_config, "trainer_type", "") or "").lower()
    if "just_grpo" in tt:
        return int(getattr(grpo_config, "just_grpo_rollout_block_length", 1))
    return int(getattr(grpo_config, "block_length", 32))


def main(grpo_config, model_config):
    set_random_seed(grpo_config.seed)

    tt_raw = (grpo_config.trainer_type or "").strip()
    if tt_raw.startswith("block_r1_"):
        r1_tt = "r1_" + tt_raw[len("block_r1_") :]
    elif tt_raw.startswith("br1_"):
        # Legacy alias (prefer block_r1_*).
        r1_tt = "r1_" + tt_raw[len("br1_") :]
    else:
        raise ValueError(
            "run_block_r1.py expects --trainer_type block_r1_* "
            "(e.g. block_r1_stable_drl, block_r1_wd1, block_r1_d1). "
            f"Got {tt_raw!r}."
        )
    grpo_config.trainer_type = r1_tt

    if not getattr(grpo_config, "use_r1", False):
        raise ValueError("run_block_r1.py requires --use_r1 true (same flag as R1 training).")

    grpo_config.use_block_r1_dataset = True

    jsonl_path = getattr(grpo_config, "block_r1_train_jsonl", None) or os.environ.get(
        "BLOCK_R1_TRAIN_JSONL"
    )
    if not jsonl_path:
        raise ValueError(
            "Set --block_r1_train_jsonl to the train.jsonl from build_block_r1 "
            "(or BLOCK_R1_TRAIN_JSONL)."
        )
    jsonl_path = os.path.abspath(jsonl_path)
    if not os.path.isfile(jsonl_path):
        raise FileNotFoundError(f"block_r1_train_jsonl not found: {jsonl_path}")

    train_set = load_block_r1_train_jsonl(jsonl_path, seed=grpo_config.seed)
    if len(train_set) == 0:
        raise ValueError("[Block-R1] Training dataset is empty.")

    # Same label columns as ``create_multi_domain_dataset`` (full loader rows copied in
    # ``build_block_r1`` via ``_train_row_to_record``). Optionally restrict with --r1_domains.
    domains_in_file = infer_block_r1_domains(train_set)
    if grpo_config.r1_domains:
        requested = [d.strip() for d in grpo_config.r1_domains.split(",") if d.strip()]
        requested_set = set(requested)
        dropped = sorted(set(domains_in_file) - requested_set)
        if dropped and rmt.is_main_process():
            warnings.warn(
                f"[Block-R1] Dropping domains not listed in --r1_domains: {dropped}. "
                "Only requested domains will be used for training.",
                stacklevel=1,
            )
        extra_req = sorted(requested_set - set(domains_in_file))
        if extra_req and rmt.is_main_process():
            warnings.warn(
                f"[Block-R1] --r1_domains lists domains with no rows in JSONL: {extra_req}. "
                "Training only uses domains that appear in the file.",
                stacklevel=1,
            )
        train_set = train_set.filter(lambda ex: ex["domain"] in requested_set)
        domain_names = requested
    else:
        domain_names = sorted(domains_in_file)

    if len(train_set) == 0:
        raise ValueError("[Block-R1] Training dataset is empty after domain filter.")

    if getattr(grpo_config, "block_r1_balance_domains", False):
        train_set, bal = _balance_domains_min_count(train_set, seed=grpo_config.seed)
        if rmt.is_main_process():
            print(f"[Block-R1] balance_domains=true → {bal}")
        if len(train_set) == 0:
            raise ValueError("[Block-R1] Training dataset is empty after domain balancing.")

    domains_for_reward = infer_block_r1_domains(train_set)
    unknown = [d for d in domains_for_reward if d not in rmt.DOMAIN_REWARD_MAP]
    if unknown:
        raise ValueError(
            f"[Block-R1] Unknown domain(s) for reward routing: {unknown}. "
            f"Known: {list(rmt.DOMAIN_REWARD_MAP.keys())}"
        )

    validate_block_r1_reward_schema(train_set, domains=sorted(domains_for_reward))

    active_reward_map = {d: rmt.DOMAIN_REWARD_MAP[d] for d in sorted(domains_for_reward)}
    unified_reward_func = rmt.create_multi_domain_reward_func(active_reward_map)
    reward_functions = [unified_reward_func]

    if rmt.is_main_process():
        print(f"[Block-R1] train.jsonl: {jsonl_path}")
        print(f"[Block-R1] Domains in file (before filter): {sorted(domains_in_file)}")
        print(f"[Block-R1] Domains used for training & rewards: {sorted(domains_for_reward)}")
        print(f"[Block-R1] domain / eval list (r1_domains order): {domain_names}")
        print(f"[Block-R1] Unified columns: {train_set.column_names}")
        print(f"[Block-R1] Trainer (maps to {r1_tt}): {tt_raw}")
        print(f"[Block-R1] Rows: {len(train_set)}")

    base_algo = r1_tt.replace("r1_", "")
    # Block-R1 training uses per-row br1_best_block_size for generation, so b1-style
    # "\\block" prompting is not required during training. However, keeping trainer_type
    # as r1_b1_* is still useful so eval callbacks can switch to b1 dynamic_generate.
    prompt_algo = base_algo[3:] if base_algo.startswith("b1_") else base_algo
    # OPSD in-loop eval uses OPSD system prompts; align prompt globals even though
    # train rows already carry baked prompts from the offline JSONL.
    if "opsd" in str(prompt_algo).lower():
        try:
            from data_utils import set_opsd_prompts  # type: ignore
        except ImportError:
            from rl.data_utils import set_opsd_prompts

        set_opsd_prompts()
    else:
        set_trainer_type(prompt_algo)

    if "just_grpo" in str(base_algo).lower() and float(getattr(grpo_config, "beta", 0.0) or 0.0) != 0.0:
        raise ValueError(
            "block_r1_just_grpo / just_grpo requires beta=0 (no KL / reference policy). "
            "Pass --beta 0 (and typically --sync_ref_model false)."
        )

    ws = int(os.environ.get("WORLD_SIZE", "1"))
    pdb = int(grpo_config.per_device_train_batch_size)
    gas = int(getattr(grpo_config, "gradient_accumulation_steps", 1) or 1)
    global_bs = pdb * max(ws, 1) * max(gas, 1)
    ng = int(getattr(grpo_config, "num_generations", 1) or 1)
    if ng > 0 and global_bs % ng != 0:
        raise ValueError(
            "[Block-R1] GRPO needs (per_device_train_batch_size * WORLD_SIZE * "
            f"gradient_accumulation_steps) divisible by num_generations; "
            f"got {pdb}*{ws}*{gas}={global_bs}, num_generations={ng}."
        )

    if (
        getattr(grpo_config, "dataloader_drop_last", False)
        and len(train_set) < global_bs
        and rmt.is_main_process()
    ):
        warnings.warn(
            f"[Block-R1] len(train_set)={len(train_set)} < global train batch {global_bs} "
            f"and dataloader_drop_last=True — a rank may see no batches.",
            stacklevel=1,
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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
                    model_to_load._tp_plan = []
            except Exception:
                pass
            return _orig_caching_allocator_warmup(model_to_load, *args, **kwargs)

        _tmu.caching_allocator_warmup = _safe_caching_allocator_warmup
    except Exception:
        pass

    from rl.hub_revisions import get_hub_revision, revision_from_model_config

    _revision = get_hub_revision(
        grpo_config.model_path,
        override=revision_from_model_config(model_config),
    )
    if rmt.is_main_process() and _revision:
        print(
            f"[Hub] model_path={grpo_config.model_path} revision={_revision} "
            f"(pinned; set HF_HUB_OFFLINE=1 to skip online Hub checks)"
        )
    try:
        _cfg = AutoConfig.from_pretrained(
            grpo_config.model_path, trust_remote_code=True, revision=_revision
        )
    except ValueError as e:
        if rmt.is_main_process():
            print(
                f"[WARN] AutoConfig failed for {grpo_config.model_path}: {e}\n"
                f"       Falling back to PretrainedConfig to read config.json."
            )
        _cfg = PretrainedConfig.from_pretrained(
            grpo_config.model_path, trust_remote_code=True, revision=_revision
        )

    _auto_map = getattr(_cfg, "auto_map", {}) or {}
    _model_type = getattr(_cfg, "model_type", "")

    if _model_type == "llada2_moe":
        # MoE + find_unused=True makes per-rank grad buckets differ under ZeRO/DDP
        # (NCCL ALLREDUCE NumelIn mismatch). LoRA-only training: keep False.
        grpo_config.ddp_find_unused_parameters = False
        _load_kwargs = dict(
            pretrained_model_name_or_path=grpo_config.model_path,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            revision=_revision,
        )
    elif _model_type == "sdar":
        _load_kwargs = dict(
            pretrained_model_name_or_path=grpo_config.model_path,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            revision=_revision,
        )
    else:
        _load_kwargs = dict(
            pretrained_model_name_or_path=grpo_config.model_path,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            quantization_config=bnb_config,
            revision=_revision,
        )

    if "AutoModelForCausalLM" in _auto_map:
        model = AutoModelForCausalLM.from_pretrained(**_load_kwargs).to(device)
    else:
        model = AutoModel.from_pretrained(**_load_kwargs).to(device)

    # SDAR can return logits=None when fuse_cross_entropy is enabled.
    # RL generation paths require explicit logits tensors.
    if "sdar" in str(getattr(model.config, "model_type", "")).lower():
        if getattr(model.config, "fuse_cross_entropy", False):
            model.config.fuse_cross_entropy = False
            if rmt.is_main_process():
                print(
                    "Disabled fuse_cross_entropy for SDAR "
                    "(RL generation requires logits)"
                )

    tokenizer = AutoTokenizer.from_pretrained(
        grpo_config.model_path, trust_remote_code=True, revision=_revision
    )
    tokenizer.pad_token = tokenizer.eos_token
    model.config.use_cache = False

    from rl.trainers.train_utils import get_mask_id as _get_mask_id

    grpo_config.mask_id = _get_mask_id(
        tokenizer=tokenizer, model=model, default=grpo_config.mask_id
    )
    if rmt.is_main_process():
        print(f"Using mask_id: {grpo_config.mask_id}")

    if not hasattr(model, "prepare_inputs_for_generation"):
        import types

        def prepare_inputs_for_generation(self, input_ids, **kwargs):
            return {"input_ids": input_ids, **kwargs}

        model.prepare_inputs_for_generation = types.MethodType(
            prepare_inputs_for_generation, model
        )

    # Keep SDAR/TraDo behavior aligned with run_train.py.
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

            if rmt.is_main_process():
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
                    if rmt.is_main_process():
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
                bl = _sdar_bl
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

        _inner_cls.forward = _sdar_inner_forward
        if rmt.is_main_process():
            print(
                f"Patched SDAR inner model with block-causal attention "
                f"(block_length={_sdar_bl})"
            )

    if getattr(model.config, "model_type", "") == "llada2_moe":
        import functools

        _llada2_block_length = getattr(grpo_config, "block_length", 32)
        _inner = getattr(model, "model", model)
        _inner_cls = _inner.__class__
        _orig_inner_fwd = _inner_cls.forward

        @functools.wraps(_orig_inner_fwd)
        def _llada2_inner_forward(
            self, input_ids=None, attention_mask=None, inputs_embeds=None, **kwargs
        ):
            if attention_mask is None:
                if input_ids is not None:
                    bs, sl = input_ids.shape[:2]
                    dev = input_ids.device
                elif inputs_embeds is not None:
                    bs, sl = inputs_embeds.shape[:2]
                    dev = inputs_embeds.device
                else:
                    return _orig_inner_fwd(
                        self, input_ids=input_ids, attention_mask=attention_mask,
                        inputs_embeds=inputs_embeds, **kwargs,
                    )
                bl = _llada2_block_length
                n_blocks = (sl + bl - 1) // bl
                block_mask = torch.tril(torch.ones(n_blocks, n_blocks, device=dev))
                attention_mask = (
                    block_mask.repeat_interleave(bl, dim=0)[:sl, :]
                    .repeat_interleave(bl, dim=1)[:, :sl]
                    .unsqueeze(0).unsqueeze(0).log().to(torch.bfloat16).expand(bs, -1, -1, -1)
                )
            return _orig_inner_fwd(
                self, input_ids=input_ids, attention_mask=attention_mask,
                inputs_embeds=inputs_embeds, **kwargs,
            )

        _inner_cls.forward = _llada2_inner_forward
        if rmt.is_main_process():
            print(f"Patched LLaDA2-MoE inner model (block_length={_llada2_block_length})")

    controller = None
    eval_callbacks = []
    eval_domains_added = set()

    for domain_name in domain_names:
        if domain_name in rmt.DATASET_MAP:
            val_dataset = rmt._make_r1_eval_dataset(tokenizer, domain_name, grpo_config)
            eval_callbacks.append(
                rmt._r1_per_domain_eval_callback(
                    domain_name,
                    eval_dataset=val_dataset,
                    tokenizer=tokenizer,
                    block_size_controller=controller,
                    gen_length=grpo_config.max_completion_length,
                    steps=grpo_config.diffusion_steps,
                    fallback_block_length=grpo_config.block_length,
                    batch_size=grpo_config.per_device_eval_batch_size,
                )
            )
            eval_domains_added.add(domain_name)

    if "guru" in domain_names:
        for ed in rmt.GURU_TRAIN_EVAL_DOMAINS:
            if ed in eval_domains_added or ed not in rmt.DATASET_MAP:
                continue
            val_dataset = rmt._make_r1_eval_dataset(tokenizer, ed, grpo_config)
            eval_callbacks.append(
                rmt._r1_per_domain_eval_callback(
                    ed,
                    eval_dataset=val_dataset,
                    tokenizer=tokenizer,
                    block_size_controller=controller,
                    gen_length=grpo_config.max_completion_length,
                    steps=grpo_config.diffusion_steps,
                    fallback_block_length=grpo_config.block_length,
                    batch_size=grpo_config.per_device_eval_batch_size,
                )
            )
            eval_domains_added.add(ed)

    primary_eval_domain = domain_names[0]
    if primary_eval_domain not in rmt.DATASET_MAP:
        for cand in (*domain_names, *rmt.GURU_TRAIN_EVAL_DOMAINS):
            if cand in rmt.DATASET_MAP:
                primary_eval_domain = cand
                break

    primary_val_dataset = None
    if primary_eval_domain in rmt.DATASET_MAP:
        primary_val_dataset = rmt._make_r1_eval_dataset(
            tokenizer, primary_eval_domain, grpo_config
        )

    peft_config = LoraConfig(
        r=model_config.lora_r,
        lora_alpha=model_config.lora_alpha,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "up_proj", "down_proj", "gate_proj",
        ],
        task_type="CAUSAL_LM",
        lora_dropout=model_config.lora_dropout,
    )

    try:
        import trl.trainer.grpo_trainer as _grpo_mod

        orig = getattr(_grpo_mod.GRPOTrainer, "_get_train_sampler", None)
        if orig is not None:
            def _wrapped_get_train_sampler(self, train_dataset=None):
                try:
                    return orig(self, train_dataset)
                except TypeError:
                    return orig(self)

            _grpo_mod.GRPOTrainer._get_train_sampler = _wrapped_get_train_sampler
    except Exception:
        pass

    R1TrainerClass = rmt.get_r1_trainer_class(r1_tt)
    if rmt.is_main_process():
        print(f"[Block-R1] Using trainer: {R1TrainerClass.__name__}")

    eval_callbacks.append(rmt.R1ControllerSaveCallback(controller))

    trainer = R1TrainerClass(
        args=grpo_config,
        model=model,
        processing_class=tokenizer,
        peft_config=peft_config,
        reward_funcs=reward_functions,
        train_dataset=train_set,
        eval_dataset=primary_val_dataset,
        callbacks=eval_callbacks,
        block_size_controller=controller,
    )

    if rmt.is_main_process():
        if wandb.run is None:
            wandb.init(project=grpo_config.wandb_project, name=grpo_config.run_name)
        from rl.trainers.wandb_utils import ensure_wandb_step_axis

        ensure_wandb_step_axis()

    trainer.train()

    if rmt.is_main_process():
        meta = {
            "mode": "block_r1_dataset",
            "train_jsonl": jsonl_path,
            "domains_in_file": sorted(domains_in_file),
            "domains_for_reward": sorted(domains_for_reward),
            "domain_names_config": domain_names,
            "trainer_type_requested": tt_raw,
            "trainer_type_r1": r1_tt,
        }
        final_path = os.path.join(grpo_config.output_dir, "r1.json")
        os.makedirs(os.path.dirname(final_path) or ".", exist_ok=True)
        with open(final_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        print(f"[Block-R1] Wrote metadata to {final_path} (no bandit controller).")


if __name__ == "__main__":
    parser = TrlParser((DiffuGRPOConfig, ModelConfig))
    grpo_config, model_config = parser.parse_args_and_config()
    grpo_config.remove_unused_columns = False
    grpo_config.label_names = ["completion_ids"]
    main(grpo_config=grpo_config, model_config=model_config)
