"""
Training / algorithm config for dLLM-RL GRPO-style trainers.

Extends HF ``TrainingArguments`` with diffusion GRPO fields (masking, block
length, trainer_type) plus method-specific knobs (wd1, Block-GRPO, OPSD, GDSD, …).
"""

from dataclasses import dataclass, field
from typing import Literal, Optional

from transformers import TrainingArguments

TrainerType = str
MaddaMaskingSchedule = Literal["cosine", "linear", "pow", "sigmoid"]


@dataclass
class DiffuGRPOConfig(TrainingArguments):
    r"""
    Configuration class for the [`GRPOTrainer`].

    Only the parameters specific to GRPO training are listed here. For details on other parameters, refer to the
    [`~transformers.TrainingArguments`] documentation.

    Using [`~transformers.HfArgumentParser`] we can turn this class into
    [argparse](https://docs.python.org/3/library/argparse#module-argparse) arguments that can be specified on the
    command line.

    Parameters:
        > Parameters that control the model and reference model

        model_init_kwargs (`dict[str, Any]` or `None`, *optional*, defaults to `None`):
            Keyword arguments for [`~transformers.AutoModelForCausalLM.from_pretrained`], used when the `model`
            argument of the [`GRPOTrainer`] is provided as a string.

        > Parameters that control the data preprocessing

        remove_unused_columns (`bool`, *optional*, defaults to `False`):
            Whether to only keep the column `"prompt"` in the dataset. If you use a custom reward function that
            requires any column other than `"prompts"` and `"completions"`, you should keep this to `False`.
        max_prompt_length (`int` or `None`, *optional*, defaults to `512`):
            Maximum length of the prompt. If the prompt is longer than this value, it will be truncated left.
        num_generations (`int` or `None`, *optional*, defaults to `8`):
            Number of generations per prompt to sample. The global batch size (num_processes * per_device_batch_size)
            must be divisible by this value.
        max_completion_length (`int` or `None`, *optional*, defaults to `256`):
            Maximum length of the generated completion.
        ds3_gather_for_generation (`bool`, *optional*, defaults to `True`):
            This setting applies to DeepSpeed ZeRO-3. If enabled, the policy model weights are gathered for generation,
            improving generation speed. However, disabling this option allows training models that exceed the VRAM
            capacity of a single GPU, albeit at the cost of slower generation. Disabling this option is not compatible
            with vLLM generation.

        > Parameters that control generation

        temperature (`float`, defaults to `0.9`):
            Temperature for sampling. The higher the temperature, the more random the completions.
        top_p (`float`, *optional*, defaults to `1.0`):
            Float that controls the cumulative probability of the top tokens to consider. Must be in (0, 1]. Set to
            `1.0` to consider all tokens.
        top_k (`int` or `None`, *optional*, defaults to `50`):
            Number of highest probability vocabulary tokens to keep for top-k-filtering. If `None`, top-k-filtering is
            disabled.
        min_p (`float` or `None`, *optional*, defaults to `None`):
            Minimum token probability, which will be scaled by the probability of the most likely token. It must be a
            value between `0.0` and `1.0`. Typical values are in the `0.01-0.2` range.
        repetition_penalty (`float`, *optional*, defaults to `1.0`):
            Float that penalizes new tokens based on whether they appear in the prompt and the generated text so far.
            Values > `1.0` encourage the model to use new tokens, while values < `1.0` encourage the model to repeat
            tokens.
        cache_implementation (`str` or `None`, *optional*, defaults to `None`):
            Implementation of the cache method for faster generation when use_vllm is set to False.

        > Parameters that control generation acceleration powered by vLLM

        use_vllm (`bool`, *optional*, defaults to `False`):
            Whether to use vLLM for generating completions. If set to `True`, ensure that a GPU is kept unused for
            training, as vLLM will require one for generation. vLLM must be installed (`pip install vllm`).
        vllm_device (`str`, *optional*, defaults to `"auto"`):
            Device where vLLM generation will run, e.g. `"cuda:1"`. If set to `"auto"` (default), the system will
            automatically select the next available GPU after the last one used for training. This assumes that
            training has not already occupied all available GPUs. If only one device is available, the device will be
            shared between both training and vLLM.
        vllm_gpu_memory_utilization (`float`, *optional*, defaults to `0.9`):
            Ratio (between 0 and 1) of GPU memory to reserve for the model weights, activations, and KV cache on the
            device dedicated to generation powered by vLLM. Higher values will increase the KV cache size and thus
            improve the model's throughput. However, if the value is too high, it may cause out-of-memory (OOM) errors
            during initialization.
        vllm_dtype (`str`, *optional*, defaults to `"auto"`):
            Data type to use for vLLM generation. If set to `"auto"`, the data type will be automatically determined
            based on the model configuration. Find the supported values in the vLLM documentation.
        vllm_max_model_len (`int` or `None`, *optional*, defaults to `None`):
            If set, the `max_model_len` to use for vLLM. This could be useful when running with reduced
            `vllm_gpu_memory_utilization`, leading to a reduced KV cache size. If not set, vLLM will use the model
            context size, which might be much larger than the KV cache, leading to inefficiencies.
        vllm_enable_prefix_caching (`bool`, *optional*, defaults to `True`):
            Whether to enable prefix caching in vLLM. If set to `True` (default), ensure that the model and the hardware
            support this feature.
        vllm_guided_decoding_regex (`str` or `None`, *optional*, defaults to `None`):
            Regex for vLLM guided decoding. If `None` (default), guided decoding is disabled.

        > Parameters that control the training

        learning_rate (`float`, *optional*, defaults to `1e-6`):
            Initial learning rate for [`AdamW`] optimizer. The default value replaces that of
            [`~transformers.TrainingArguments`].
        beta (`float`, *optional*, defaults to `0.04`):
            KL coefficient. If `0.0`, the reference model is not loaded, reducing memory usage and improving training
            speed, but may be numerically unstable for long training runs.
        num_iterations (`int`, *optional*, defaults to `1`):
            Number of iterations per batch (denoted as μ in the algorithm).
        epsilon (`float`, *optional*, defaults to `0.2`):
            Epsilon value for clipping.
        reward_weights (`list[float]` or `None`, *optional*, defaults to `None`):
            Weights for each reward function. Must match the number of reward functions. If `None`, all rewards are
            weighted equally with weight `1.0`.
        sync_ref_model (`bool`, *optional*, defaults to `False`):
            Whether to synchronize the reference model with the active model every `ref_model_sync_steps` steps, using
            the `ref_model_mixup_alpha` parameter. This synchronization originites from the
            [TR-DPO](https://huggingface.co/papers/2404.09656) paper.
        ref_model_mixup_alpha (`float`, *optional*, defaults to `0.6`):
            α parameter from the [TR-DPO](https://huggingface.co/papers/2404.09656) paper, which controls the mix
            between the current policy and the previous reference policy during updates. The reference policy is
            updated according to the equation: `π_ref = α * π_θ + (1 - α) * π_ref_prev`. To use this parameter, you
            must set `sync_ref_model=True`.
        ref_model_sync_steps (`int`, *optional*, defaults to `512`):
            τ parameter from the [TR-DPO](https://huggingface.co/papers/2404.09656) paper, which determines how
            frequently the current policy is synchronized with the reference policy. To use this parameter, you must
            set `sync_ref_model=True`.

        > Parameters that control the logging

        log_completions (`bool`, *optional*, defaults to `False`):
            Whether to log a sample of (prompt, completion) pairs every `logging_steps` steps. If `rich` is
            installed, it prints the sample. If `wandb` logging is enabled, it logs it to `wandb`.
    """

    # Parameters that control the model and reference model
    model_init_kwargs: Optional[dict] = field(
        default=None,
        metadata={
            "help": "Keyword arguments for `transformers.AutoModelForCausalLM.from_pretrained`, used when the `model` "
            "argument of the `GRPOTrainer` is provided as a string."
        },
    )

    # Parameters that control the data preprocessing
    # The default value remove_unused_columns is overwritten from the parent class, because in GRPO we usually rely on
    # additional columns to compute the reward
    remove_unused_columns: Optional[bool] = field(
        default=False,
        metadata={
            "help": "Whether to only keep the column 'prompt' in the dataset. If you use a custom reward function "
            "that requires any column other than 'prompts' and 'completions', you should keep this to `False`."
        },
    )
    max_prompt_length: Optional[int] = field(
        default=256,
        metadata={
            "help": "Maximum length of the prompt. If the prompt is longer than this value, it will be truncated left."
        },
    )
    model_path: Optional[str] = field(
        default="",
    )
    sft_path: Optional[str] = field(
        default="",
    )
    trainer_type: Optional[TrainerType] = field(
        default="d1",
        metadata={"help": "Training method that we use"},
    )
    madda_maskingSchedule: Optional[MaddaMaskingSchedule] = field(
        default="linear",
        metadata={"help": "Masking schedule for MADDA. Used for random samples"},
    )

    use_p_ref_weight: Optional[bool] = field(
        default=False,
        metadata={
            "help": "Whether to use pi ref in the weight of rev_grpo_trainer_d1clip. Not the same as using it in importance sampling"
        },
    )
    wandb_project: Optional[str] = field(
        default="var-diff",
        metadata={"help": "wandb project to report to"},
    )

    likelihood_estimation: Optional[str] = field(
        default="mix",
        metadata={"help": "Likelihood estimation method."},
    )

    num_generations: Optional[int] = field(
        default=8,
        metadata={
            "help": "Number of generations to sample. The global batch size (num_processes * per_device_batch_size) "
            "must be divisible by this value."
        },
    )
    max_completion_length: Optional[int] = field(
        default=256,
        metadata={"help": "Maximum length of the generated completion."},
    )
    ds3_gather_for_generation: bool = field(
        default=True,
        metadata={
            "help": "This setting applies to DeepSpeed ZeRO-3. If enabled, the policy model weights are gathered for "
            "generation, improving generation speed. However, disabling this option allows training models that "
            "exceed the VRAM capacity of a single GPU, albeit at the cost of slower generation. Disabling this option "
            "is not compatible with vLLM generation."
        },
    )

    # Parameters that control generation, following d1 and rl settings
    temperature: float = field(
        default=0.9,
        metadata={
            "help": "Temperature for sampling. The higher the temperature, the more random the completions."
        },
    )
    top_p: float = field(
        default=1.0,
        metadata={
            "help": "Float that controls the cumulative probability of the top tokens to consider. Must be in (0, 1]. "
            "Set to 1.0 to consider all tokens."
        },
    )
    top_k: Optional[int] = field(
        default=50,
        metadata={
            "help": "Number of highest probability vocabulary tokens to keep for top-k-filtering. If `None`, "
            "top-k-filtering is disabled."
        },
    )
    min_p: Optional[float] = field(
        default=None,
        metadata={
            "help": "Minimum token probability, which will be scaled by the probability of the most likely token. It "
            "must be a value between 0.0 and 1.0. Typical values are in the 0.01-0.2 range."
        },
    )
    repetition_penalty: float = field(
        default=1.0,
        metadata={
            "help": "Float that penalizes new tokens based on whether they appear in the prompt and the generated "
            "text so far. Values > 1.0 encourage the model to use new tokens, while values < 1.0 encourage the model "
            "to repeat tokens."
        },
    )
    cache_implementation: Optional[str] = field(
        default=None,
        metadata={
            "help": "Implementation of the cache method for faster generation when use_vllm is set to False."
        },
    )

    # Parameters that control generation acceleration powered by vLLM
    use_vllm: Optional[bool] = field(
        default=False,
        metadata={
            "help": "Whether to use vLLM for generating completions. If set to `True`, ensure that a GPU is kept "
            "unused for training, as vLLM will require one for generation. vLLM must be installed "
            "(`pip install vllm`)."
        },
    )
    vllm_device: Optional[str] = field(
        default="auto",
        metadata={
            "help": "Device where vLLM generation will run, e.g. 'cuda:1'. If set to 'auto' (default), the system "
            "will automatically select the next available GPU after the last one used for training. This assumes "
            "that training has not already occupied all available GPUs."
        },
    )
    vllm_gpu_memory_utilization: float = field(
        default=0.9,
        metadata={
            "help": "Ratio (between 0 and 1) of GPU memory to reserve for the model weights, activations, and KV "
            "cache on the device dedicated to generation powered by vLLM. Higher values will increase the KV cache "
            "size and thus improve the model's throughput. However, if the value is too high, it may cause "
            "out-of-memory (OOM) errors during initialization."
        },
    )
    vllm_dtype: Optional[str] = field(
        default="auto",
        metadata={
            "help": "Data type to use for vLLM generation. If set to 'auto', the data type will be automatically "
            "determined based on the model configuration. Find the supported values in the vLLM documentation."
        },
    )
    vllm_max_model_len: Optional[int] = field(
        default=None,
        metadata={
            "help": "If set, the `max_model_len` to use for vLLM. This could be useful when running with reduced "
            "`vllm_gpu_memory_utilization`, leading to a reduced KV cache size. If not set, vLLM will use the model "
            "context size, which might be much larger than the KV cache, leading to inefficiencies."
        },
    )
    vllm_enable_prefix_caching: Optional[bool] = field(
        default=True,
        metadata={
            "help": "Whether to enable prefix caching in vLLM. If set to `True` (default), ensure that the model and "
            "the hardware support this feature."
        },
    )
    vllm_guided_decoding_regex: Optional[str] = field(
        default=None,
        metadata={
            "help": "Regex for vLLM guided decoding. If `None` (default), guided decoding is disabled."
        },
    )

    # Parameters that control the training
    learning_rate: float = field(
        default=1e-6,
        metadata={
            "help": "Initial learning rate for `AdamW` optimizer. The default value replaces that of "
            "`transformers.TrainingArguments`."
        },
    )
    beta: float = field(
        default=0.04,
        metadata={
            "help": "KL coefficient. If `0.0`, the reference model is not loaded, reducing memory usage and improving "
            "training speed, but may be numerically unstable for long training runs."
        },
    )
    num_iterations: int = field(
        default=1,
        metadata={
            "help": "Number of iterations per batch (denoted as μ in the algorithm)."
        },
    )
    epsilon: float = field(
        default=0.2,
        metadata={"help": "Epsilon value for clipping."},
    )
    epsilon_high: Optional[float] = field(
        default=None,
        metadata={
            "help": "Upper-bound epsilon value for clipping. If not specified, it defaults to the same value as the "
            "lower-bound specified in argument `epsilon`. Paper DAPO recommends `0.28`."
        },
    )
    reward_weights: Optional[list[float]] = field(
        default=None,
        metadata={
            "help": "Weights for each reward function. Must match the number of reward functions. If `None`, all "
            "rewards are weighted equally with weight `1.0`."
        },
    )
    scale_rewards: bool = field(
        default=True,
        metadata={
            "help": "Whether to scale the rewards by dividing them by their standard deviation. If `True` (default), "
            "the rewards are normalized by the standard deviation, ensuring they have unit variance. If `False`, no "
            "scaling is applied."
        },
    )
    sync_ref_model: bool = field(
        default=False,
        metadata={
            "help": "Whether to synchronize the reference model with the active model every `ref_model_sync_steps` "
            "steps, using the `ref_model_mixup_alpha` parameter."
        },
    )
    ref_model_mixup_alpha: float = field(
        default=0.6,
        metadata={
            "help": "α parameter from the TR-DPO paper, which controls the mix between the current policy and the "
            "previous reference policy during updates. The reference policy is updated according to the equation: "
            "`π_ref = α * π_θ + (1 - α) * π_ref_prev`. To use this parameter, you must set `sync_ref_model=True`."
        },
    )
    ref_model_sync_steps: int = field(
        default=512,
        metadata={
            "help": "τ parameter from the TR-DPO paper, which determines how frequently the current policy is "
            "synchronized with the reference policy. To use this parameter, you must set `sync_ref_model=True`."
        },
    )

    # Parameters that control the logging
    log_completions: bool = field(
        default=False,
        metadata={"help": "Whether to log the completions during training."},
    )

    generation_batch_size: Optional[int] = field(
        default=4,
        metadata={
            "help": "Batch size for generation. If not set, the batch size will be equal to the number of generations."
        },
    )

    block_length: Optional[int] = field(
        default=64,
        metadata={"help": "diffusion block length"},
    )
    diffusion_steps: Optional[int] = field(
        default=64,
    )
    cfg_scale: Optional[float] = field(
        default=0.0,
    )
    remasking: Optional["str"] = field(
        default="low_confidence",
    )
    dataset: Optional[str] = field(
        default="gsm8k",
    )
    epsilon: float = field(
        default=0.2,
        metadata={"help": "Epsilon value for clipping."},
    )
    p_mask_prompt: float = field(
        default=0.3,
        metadata={"help": "Probability of masking the prompt."},
    )
    mask_id: int = field(
        default=126336,
        metadata={"help": "Mask token id. Default is from Llada"},
    )
    random_masking: bool = field(
        default=True,
        metadata={"help": "Whether to randomly mask tokens."},
    )
    # GDPO likelihood estimation
    logp_estimator: str = field(
        default="gauss-2",
        metadata={
            "help": "Method for likelihood estimation. Options: 'mc', 'gauss-x', etc. "
            "Will be passed to the likelihood estimator."
        },
    )

    # R1: Cross-Domain Dynamic Block Size RL
    use_r1: bool = field(
        default=False,
        metadata={
            "help": "Enable R1 cross-domain dynamic block size adaptation. "
            "When True, block sizes are selected per-domain via a multi-armed bandit."
        },
    )
    r1_domains: Optional[str] = field(
        default=None,
        metadata={
            "help": "Comma-separated domain names for R1 multi-domain training. "
            "E.g. 'math,countdown,kodcode,mmlu'. Each domain loads its own dataset and reward."
        },
    )
    r1_block_size_candidates: str = field(
        default="16,32,64,128",
        metadata={
            "help": "Comma-separated block size candidates for R1 bandit selection."
        },
    )
    r1_block_size_lr: float = field(
        default=0.1,
        metadata={"help": "EMA learning rate for block size Q-value updates."},
    )
    r1_exploration_rate: float = field(
        default=0.3,
        metadata={"help": "Epsilon-greedy exploration rate for block size selection."},
    )
    r1_efficiency_weight: float = field(
        default=0.1,
        metadata={
            "help": "Weight γ for block size efficiency bias in R1 bandit update: "
            "signal = advantage + γ * b / b_max  (larger block = more parallel = bonus)."
        },
    )
    r1_adaptive_proto: bool = field(
        default=False,
        metadata={
            "help": "R1: use DSCB adaptive prototypes (dynamic centroids + per-proto Q) "
            "instead of fixed per-domain centroids. Eval/test route by nearest prototype."
        },
    )
    r1_max_prototypes: int = field(
        default=64,
        metadata={"help": "Max prototype slots when r1_adaptive_proto is True."},
    )
    r1_proto_gamma: float = field(
        default=2.5,
        metadata={
            "help": "DSCB confidence multiplier γ: new prototype if "
            "s_max < μ - γ·σ (similarity vs nearest centroid)."
        },
    )
    r1_proto_beta_sim: float = field(
        default=0.1,
        metadata={"help": "EMA β for online μ and σ² of per-prototype similarities."},
    )
    r1_proto_min_samples_stat: int = field(
        default=3,
        metadata={
            "help": "Minimum assignments to a prototype before DSCB outlier test applies."
        },
    )

    # Block-R1: offline JSONL with per-row ``br1_best_block_size`` (see ``rl.block_r1`` / ``run_block_r1``)
    use_block_r1_dataset: bool = field(
        default=False,
        metadata={
            "help": "Use each sample's br1_best_block_size from the dataset for generation "
            "(no R1 bandit). Requires train.jsonl from build_block_r1."
        },
    )
    block_r1_train_jsonl: Optional[str] = field(
        default=None,
        metadata={
            "help": "Path to train.jsonl (block_r1 multi-domain export). "
            "Used when use_block_r1_dataset is True."
        },
    )
    block_r1_balance_domains: bool = field(
        default=False,
        metadata={
            "help": "Block-R1: balance domains in offline train.jsonl by subsampling "
            "each domain to the same size (min count across domains), then shuffling. "
            "If false, sampling follows the JSONL per-domain frequencies."
        },
    )

    # Block-GRPO: dLLM predicts block size in a 1-token prefix (no external memory)
    use_block_grpo: bool = field(
        default=False,
        metadata={
            "help": "Enable Block-GRPO: the dLLM outputs a block-size scalar as the first "
            "completion token (block_length=1), then generates the body with that block size."
        },
    )
    block_grpo_teacher_force_size_token: bool = field(
        default=True,
        metadata={
            "help": "During training, teacher-force the first completion token to the "
            "stratified block size assigned to each GRPO rollout."
        },
    )
    block_grpo_infer_fallback_block_size: int = field(
        default=8,
        metadata={
            "help": "At eval / inference, if the 1-token block-size prefix is not a "
            "recognizable candidate digit, use this block size (snapped to candidates)."
        },
    )
    block_grpo_phase1_mode: str = field(
        default="auto",
        metadata={
            "help": "Phase-1 size token selection. auto: teacher-inject stratified "
            "candidates during training; constrained candidate-logit argmax at eval. "
            "teacher: always inject stratified tokens when forced sizes are set. "
            "constrained_logits: always argmax over candidate digit logits. "
            "diffusion: legacy 1-token diffusion sample + decode."
        },
    )
    block_grpo_single_domain: Optional[str] = field(
        default=None,
        metadata={
            "help": "If set, train on this single domain only (overrides multi-domain list). "
            "Equivalent to BLOCK_GRPO_DOMAINS=<one> with --dataset <same>."
        },
    )
    # Block-Memory: external learnable memory bank (former Block-GRPO)
    use_block_memory: bool = field(
        default=False,
        metadata={
            "help": "Enable Block-Memory: retrieve block size from a learnable memory bank "
            "over prompt embeddings (no dLLM size token)."
        },
    )
    block_grpo_block_size_candidates: str = field(
        default="1,4,8,16,32,64",
        metadata={
            "help": "Comma-separated block size candidates for Block-GRPO / Block-Memory."
        },
    )
    block_memory_block_size_candidates: Optional[str] = field(
        default=None,
        metadata={"help": "Block-Memory candidates; defaults to block_grpo_block_size_candidates."},
    )
    block_grpo_lr: float = field(
        default=0.1,
        metadata={"help": "EMA learning rate for Block-GRPO memory updates."},
    )
    block_grpo_memory_lr: Optional[float] = field(
        default=None,
        metadata={
            "help": "Optimizer learning rate for the Block-GRPO memory bank parameter group. "
            "If None, uses the global learning_rate."
        },
    )
    block_grpo_memory_weight_decay: float = field(
        default=0.0,
        metadata={
            "help": "Weight decay for Block-GRPO memory bank parameter group (default: 0)."
        },
    )
    block_grpo_exploration_rate: float = field(
        default=0.1,
        metadata={"help": "Epsilon-greedy exploration rate for Block-GRPO selection."},
    )
    block_grpo_temperature: float = field(
        default=1.0,
        metadata={"help": "Softmax temperature for Block-GRPO energy retrieval."},
    )
    block_grpo_efficiency_weight: float = field(
        default=0.1,
        metadata={
            "help": "Block-GRPO efficiency bonus: add α*(b/b_max) to reward before GRPO "
            "normalization (favors larger block sizes when accuracy is equal)."
        },
    )
    block_grpo_lambda_z: float = field(
        default=1.0,
        metadata={"help": "Weight for the high-level Block-GRPO loss term L_z."},
    )
    block_grpo_clip_eps: float = field(
        default=0.2,
        metadata={"help": "Clip epsilon for Block-GRPO high-level ratio r(z)."},
    )
    block_grpo_group_stratify: bool = field(
        default=True,
        metadata={
            "help": "If True, assign diverse block sizes within each GRPO group "
            "(approx. without replacement) when possible."
        },
    )
    block_grpo_memory_path: Optional[str] = field(
        default=None,
        metadata={
            "help": "Block-Memory: optional path to block_memory_bank.json for initialization."
        },
    )
    block_memory_memory_path: Optional[str] = field(
        default=None,
        metadata={"help": "Alias for block_grpo_memory_path (Block-Memory bank JSON)."},
    )
    block_grpo_save_memory: bool = field(
        default=True,
        metadata={"help": "Block-Memory: save block_memory_bank.json alongside checkpoints."},
    )
    block_memory_save_memory: bool = field(
        default=True,
        metadata={"help": "Block-Memory: save block_memory_bank.json alongside checkpoints."},
    )
    block_grpo_domains: Optional[str] = field(
        default="gsm8k,math,countdown,sudoku,kodcode,knights_and_knaves",
        metadata={
            "help": "Comma-separated domain names for Block-GRPO / Block-Memory multi-domain training. "
            "When set and contains >1 domain, training data is mixed with equal per-domain sampling. "
            "This does NOT use Block-R1 offline block-size labels."
        },
    )
    block_memory_domains: Optional[str] = field(
        default=None,
        metadata={"help": "Block-Memory multi-domain list; defaults to block_grpo_domains."},
    )
    block_grpo_balance_domains: bool = field(
        default=True,
        metadata={
            "help": "If True, balance Block-GRPO multi-domain training by subsampling each domain "
            "to the minimum domain size before concatenation and shuffle."
        },
    )
    block_grpo_eval_domains: Optional[str] = field(
        default=None,
        metadata={
            "help": "Comma-separated domains for in-training eval callbacks. "
            "If None, uses block_grpo_domains when multi-domain training is enabled, "
            "otherwise falls back to --dataset."
        },
    )

    # StableDRL (SPG + ELBO/EUBO mix + optional SNIS; ported from dLLM-DRL)
    # Defaults match dLLM-DRL ``SPGConfig`` / ``training_loop_spg_snis`` (use_snis off, num_mc_samples=1).
    # If False, will not use SNIS and only use ELBO/EUBO for SPG.
    # If True, will use SNIS and ELBO/EUBO for StableDRL.
    stable_drl_use_snis: bool = field(
        default=True,
        metadata={"help": "Enable self-normalized importance sampling stabilization (dLLM-DRL default: false)."},
    )
    stable_drl_ais_clip_iw: float = field(
        default=5.0,
        metadata={"help": "Clip importance weights (linear scale) for SNIS."},
    )
    stable_drl_spg_beta: float = field(
        default=1.5,
        metadata={"help": "EUBO temperature β (eubo_beta in SPGConfig)."},
    )
    stable_drl_spg_omega: float = field(
        default=0.5,
        metadata={"help": "Mix weight for ELBO/EUBO (mix_weight); 0=ELBO, 1=EUBO, else mix."},
    )
    stable_drl_logp_estimation: Optional[str] = field(
        default=None,
        metadata={
            "help": "Override: 'mix'|'elbo'|'eubo'|'zero'. If None, derived from stable_drl_spg_omega."
        },
    )
    stable_drl_num_mc_samples: int = field(
        default=1,
        metadata={"help": "MC samples num_t in SPG forward process (dLLM-DRL default: 1)."},
    )
    stable_drl_p_mask_perturb: float = field(
        default=0.15,
        metadata={"help": "Prompt mask probability for SPG forward process."},
    )
    stable_drl_forward_type: str = field(
        default="block_random",
        metadata={"help": "SPG forward_type: block_random | block_all | random | all."},
    )
    stable_drl_anti_short_boxed: bool = field(
        default=True,
        metadata={"help": "Add anti-short-\\boxed-only shaping reward (dLLM-DRL default)."},
    )
    stable_drl_advantage_mode: str = field(
        default="center",
        metadata={
            "help": "Grouped advantages: 'center' = r - mean_g (dLLM-DRL llada_svpo.generate_and_score_completions_spg); "
            "'grpo_std' = (r-mean_g)/(std_g+eps) like d1/wd1 in this repo."
        },
    )

    # JustGRPO (ported from LeapLabTHU/JustGRPO; AR rollout + exact AR log-prob GRPO)
    just_grpo_rollout_block_length: int = field(
        default=1,
        metadata={
            "help": "Block length during JustGRPO rollout (1 = autoregressive left-to-right)."
        },
    )
    just_grpo_rollout_steps: Optional[int] = field(
        default=None,
        metadata={
            "help": "Denoising steps during JustGRPO rollout. Default: max_completion_length."
        },
    )
    just_grpo_gain: float = field(
        default=1.0,
        metadata={"help": "Loss scale gain (matches JustGRPO logprob_loss gain)."},
    )

    # ESPO (ported from dLLM-ESPO; ELBO-based sequence-level policy optimization)
    espo_num_mc: int = field(
        default=2,
        metadata={"help": "ESPO: number of Monte Carlo mask seeds per iteration for ELBO estimation."},
    )
    espo_reduce_var: bool = field(
        default=True,
        metadata={"help": "ESPO: use coupled estimator to reduce ELBO variance (matches dLLM-ESPO default)."},
    )

    # OPSD (On-policy Self-distillation via generalized JSD; ported from d-OPSD)
    opsd_batch_divide: int = field(
        default=12,
        metadata={
            "help": "Micro-steps per rollout; set num_iterations to the same value. "
            "Splits trajectory JSD backward to reduce OOM."
        },
    )
    opsd_passk: int = field(
        default=1,
        metadata={"help": "Max reasoning trajectories per prompt (pass@k sampling)."},
    )
    opsd_passk_temperature: float = field(
        default=0.7,
        metadata={"help": "Temperature for pass@k re-sampling when first trajectory is wrong."},
    )
    opsd_teacher_retain_ratio: float = field(
        default=0.25,
        metadata={"help": "Fraction of future tokens injected into teacher trajectory per step."},
    )
    opsd_fixed_teacher: bool = field(
        default=False,
        metadata={"help": "If True and using PEFT, teacher forward disables LoRA adapters."},
    )
    opsd_top_k_loss: Optional[int] = field(
        default=None,
        metadata={"help": "Restrict JSD to teacher top-k tokens (None = full vocab)."},
    )
    opsd_jsd_beta: float = field(
        default=0.5,
        metadata={"help": "Generalized JSD interpolation β (0=forward KL, 1=reverse KL)."},
    )
    opsd_jsd_token_clip: Optional[float] = field(
        default=None,
        metadata={"help": "Per-token JSD clip before reduction (None = no clip)."},
    )
    opsd_add_ref: bool = field(
        default=False,
        metadata={"help": "Use teacher_prompt with reference solution (AR-style OPSD ablation)."},
    )
    opsd_diff_student_mask: bool = field(
        default=False,
        metadata={"help": "Use student mask-diff positions instead of teacher top-2 confidence."},
    )
    opsd_sudoku_threshold: float = field(
        default=0.9,
        metadata={"help": "Sudoku cell accuracy threshold to apply JSD loss."},
    )
    opsd_debug: bool = field(
        default=False,
        metadata={"help": "Verbose OPSD logging."},
    )
    opsd_generation_batch_size: int = field(
        default=1,
        metadata={"help": "Prompts per diffusion generation chunk (keep 1 for trajectory memory)."},
    )
    opsd_teacher_max_prompt_length: Optional[int] = field(
        default=None,
        metadata={"help": "Max teacher prompt length when opsd_add_ref is True."},
    )
    opsd_domains: Optional[str] = field(
        default=None,
        metadata={
            "help": "Comma-separated domains for multi-domain OPSD training (like block_grpo_domains). "
            "If set with trainer_type opsd/b1_opsd, merges and balances domains via create_multi_domain_dataset."
        },
    )
    opsd_balance_domains: bool = field(
        default=True,
        metadata={"help": "Balance opsd_domains to min domain size before shuffle."},
    )

    # d2 step merge (This is the number of denoising-trajectory segments in d2 method)
    d2_N: int = field(
        default=1,
        metadata={
            "help": "d2-StepMerge: number of denoising-trajectory segments (N=1 ≈ DiffuGRPO). "
            "Require gradient_accumulation_steps %% d2_N == 0. Scripts typically use N=8 with "
            "grad_accum=16 (gsm8k) or N=16 with grad_accum=32 (math/countdown)."
        },
    )

    # GDSD
    gdsd_psi: float = field(
        default=10.0,
        metadata={"help": "Guidance strength ψ for GDSD MSE target (ΔS/L ≈ ψ·A)."},
    )
    gdsd_num_mc: int = field(
        default=2,
        metadata={"help": "Monte-Carlo mask samples per denoise-score estimate."},
    )
    gdsd_use_tlc: bool = field(
        default=True,
        metadata={"help": "Use TLC (logit centralization + time reweighting)."},
    )
    gdsd_reduce_var: bool = field(
        default=True,
        metadata={"help": "Coupled complementary masking on the non-TLC path."},
    )
    gdsd_leave_one_out: bool = field(
        default=True,
        metadata={"help": "Leave-one-out advantages within GRPO groups."},
    )
    gdsd_domains: Optional[str] = field(
        default=None,
        metadata={"help": "Comma-separated domains for multi-domain GDSD."},
    )

    use_hiblock: bool = field(
        default=False,
        metadata={
            "help": "Enable HiBlock: the dLLM outputs a block-size scalar as the first "
            "completion token (block_length=1), then generates the body with that block size."
        },
    )
    hiblock_teacher_force_size_token: bool = field(
        default=True,
        metadata={
            "help": "During training, teacher-force the first completion token to the "
            "stratified block size assigned to each GRPO rollout."
        },
    )
    hiblock_infer_fallback_block_size: int = field(
        default=8,
        metadata={
            "help": "At eval / inference, if the 1-token block-size prefix is not a "
            "recognizable candidate digit, use this block size (snapped to candidates)."
        },
    )
    hiblock_phase1_mode: str = field(
        default="auto",
        metadata={
            "help": "Phase-1 size token selection. auto: teacher-inject stratified "
            "candidates during training; constrained candidate-logit argmax at eval. "
            "teacher: always inject stratified tokens when forced sizes are set. "
            "constrained_logits: always argmax over candidate digit logits. "
            "diffusion: legacy 1-token diffusion sample + decode."
        },
    )
    hiblock_single_domain: Optional[str] = field(
        default=None,
        metadata={
            "help": "If set, train on this single domain only (overrides multi-domain list). "
            "Equivalent to HIBLOCK_DOMAINS=<one> with --dataset <same>."
        },
    )
    # Block-Memory: external learnable memory bank.
    use_block_memory: bool = field(
        default=False,
        metadata={
            "help": "Enable Block-Memory: retrieve block size from a learnable memory bank "
            "over prompt embeddings (no dLLM size token)."
        },
    )
    hiblock_block_size_candidates: str = field(
        default="1,4,8,16,32,64",
        metadata={
            "help": "Comma-separated block size candidates for HiBlock / Block-Memory. "
            "HiBlock launch scripts use the safer 4,8,16,32 subset."
        },
    )
    block_memory_block_size_candidates: Optional[str] = field(
        default=None,
        metadata={"help": "Block-Memory candidates; defaults to hiblock_block_size_candidates."},
    )
    hiblock_lr: float = field(
        default=0.1,
        metadata={"help": "EMA learning rate for HiBlock memory updates."},
    )
    hiblock_memory_lr: Optional[float] = field(
        default=None,
        metadata={
            "help": "Optimizer learning rate for the HiBlock memory bank parameter group. "
            "If None, uses the global learning_rate."
        },
    )
    hiblock_memory_weight_decay: float = field(
        default=0.0,
        metadata={
            "help": "Weight decay for HiBlock memory bank parameter group (default: 0)."
        },
    )
    hiblock_exploration_rate: float = field(
        default=0.1,
        metadata={"help": "Epsilon-greedy exploration rate for HiBlock selection."},
    )
    hiblock_temperature: float = field(
        default=1.0,
        metadata={"help": "Softmax temperature for HiBlock energy retrieval."},
    )
    hiblock_efficiency_weight: float = field(
        default=0.3,
        metadata={
            "help": "Maximum HiBlock nominal-parallelism bonus. In the recommended "
            "quality_gated mode this is applied only to task-competitive samples."
        },
    )
    hiblock_efficiency_mode: str = field(
        default="quality_gated",
        metadata={
            "help": "HiBlock reward shaping: quality_gated (recommended), "
            "legacy_linear, or off."
        },
    )
    hiblock_efficiency_warmup_steps: int = field(
        default=100,
        metadata={
            "help": "Optimizer steps before enabling the HiBlock parallelism bonus."
        },
    )
    hiblock_min_prompt_length: int = field(
        default=768,
        metadata={
            "help": "HiBlock-only lower bound for max_prompt_length. Set 0 to keep the "
            "global max_prompt_length unchanged."
        },
    )
    hiblock_lambda_z: float = field(
        default=1.0,
        metadata={
            "help": "Reserved compatibility field. The current HiBlock prefix and body "
            "share the base RL objective; no separate L_z is added."
        },
    )
    hiblock_clip_eps: float = field(
        default=0.2,
        metadata={
            "help": "Reserved compatibility field; there is no separate high-level r(z) "
            "ratio in the current shared-objective implementation."
        },
    )
    hiblock_group_stratify: bool = field(
        default=True,
        metadata={
            "help": "If True, assign diverse block sizes within each GRPO group "
            "(approx. without replacement) when possible."
        },
    )
    hiblock_behavior_weight_lambda: float = field(
        default=0.0,
        metadata={
            "help": "Rollout weight w = (1 - lambda) + lambda * pi_old(c|x) / q(c|x) on the surrogate, "
            "with q = 1/|C| under balanced assignment. 0 keeps the original objective untouched."
        },
    )
    hiblock_behavior_weight_temperature: float = field(
        default=1.0,
        metadata={"help": "Softmax temperature of the old block-size policy used for the behaviour weight."},
    )
    hiblock_behavior_diagnostics: bool = field(
        default=False,
        metadata={"help": "Log old block-size probabilities and per-size advantages even when lambda is 0."},
    )
    hiblock_memory_path: Optional[str] = field(
        default=None,
        metadata={
            "help": "Block-Memory: optional path to block_memory_bank.json for initialization."
        },
    )
    block_memory_memory_path: Optional[str] = field(
        default=None,
        metadata={"help": "Alias for hiblock_memory_path (Block-Memory bank JSON)."},
    )
    hiblock_save_memory: bool = field(
        default=True,
        metadata={"help": "Block-Memory: save block_memory_bank.json alongside checkpoints."},
    )
    block_memory_save_memory: bool = field(
        default=True,
        metadata={"help": "Block-Memory: save block_memory_bank.json alongside checkpoints."},
    )
    hiblock_domains: Optional[str] = field(
        default="gsm8k,math,countdown,sudoku,kodcode,knights_and_knaves",
        metadata={
            "help": "Comma-separated domain names for HiBlock / Block-Memory multi-domain training. "
            "When set and contains >1 domain, training data is mixed with equal per-domain sampling. "
            "This does NOT use Block-R1 offline block-size labels."
        },
    )
    block_memory_domains: Optional[str] = field(
        default=None,
        metadata={"help": "Block-Memory multi-domain list; defaults to hiblock_domains."},
    )
    hiblock_balance_domains: bool = field(
        default=True,
        metadata={
            "help": "If True, balance HiBlock multi-domain training by subsampling each domain "
            "to the minimum domain size before concatenation and shuffle."
        },
    )
    hiblock_eval_domains: Optional[str] = field(
        default=None,
        metadata={
            "help": "Comma-separated domains for in-training eval callbacks. "
            "If None, uses hiblock_domains when multi-domain training is enabled, "
            "otherwise falls back to --dataset."
        },
    )
    hiblock_eval_generation_batch_size: int = field(
        default=8,
        metadata={
            "help": "Maximum in-training HiBlock generation batch for LLaDA2. "
            "Separate from per_device_eval_batch_size to avoid oversized ROCm logits."
        },
    )

    use_cld: bool = field(
        default=False,
        metadata={"help": "Enable fixed-state position-token trajectory alignment."},
    )
    cld_trajectory_alpha: float = field(
        default=0.5,
        metadata={
            "help": "Weight of the token component inside the unified trajectory "
            "discrepancy: D_traj = alpha * D_token + (1 - alpha) * D_order."
        },
    )
    cld_lambda_trajectory: float = field(
        default=2.0,
        metadata={
            "help": 'Trajectory alignment coefficient in L_total = L_RL_new + cld_lambda_trajectory * D_traj.'
        },
    )
    # Deprecated component coefficients, unset by default. When either is given
    # it is mapped exactly onto (alpha, lambda_trajectory) by
    # rl.cld_objective.cld_trajectory_weights, so pre-unification configs and
    # in-flight runs keep their existing optimisation behaviour.
    cld_lambda_token: Optional[float] = field(
        default=None,
        metadata={
            "help": "Deprecated: use cld_trajectory_alpha/cld_lambda_trajectory. "
            "Mapped to lambda_traj=token+order, alpha=token/(token+order)."
        },
    )
    cld_lambda_order: Optional[float] = field(
        default=None,
        metadata={
            "help": "Deprecated: use cld_trajectory_alpha/cld_lambda_trajectory. "
            "Mapped to lambda_traj=token+order, alpha=token/(token+order)."
        },
    )
    cld_memory_size: int = field(
        default=256,
        metadata={"help": "Total memory capacity when cld_memory_per_domain is zero."},
    )
    cld_memory_per_domain: int = field(
        default=0,
        metadata={
            "help": "Memory capacity per observed domain. A positive value sets total capacity "
            "to this value multiplied by the number of observed domains. Zero uses cld_memory_size."
        },
    )
    cld_memory_batch_size: int = field(
        default=1,
        metadata={"help": "Historical trajectory records aligned per update."},
    )
    cld_capture_batch_size: int = field(default=1, metadata={"help": "Concurrent LLaDA2 capture trajectories."})
    cld_state_micro_batch_size: int = field(default=1, metadata={"help": "Concurrent same-shape CLD teacher/alignment states."})
    cld_trajectory_states_per_block: int = field(
        default=1,
        metadata={"help": "Real historical diffusion states stored per block."},
    )
    cld_states_per_update: int = field(
        default=1,
        metadata={"help": "Stored states differentiated per trajectory record/update."},
    )
    cld_gradient_checkpointing: bool = field(
        default=True,
        metadata={"help": "Recompute auxiliary state forwards during backward to bound VRAM."},
    )
    cld_teacher_top_k: int = field(
        default=32,
        metadata={"help": "Stored teacher probabilities per position; 0 stores full vocabulary."},
    )
    cld_ranking_temperature: float = field(
        default=0.1,
        metadata={"help": "Temperature of the logistic position-ranking surrogate."},
    )
    cld_max_order_pairs: int = field(
        default=0,
        metadata={"help": "Maximum same-block masked pairs per state; 0 uses every pair."},
    )
    cld_candidate_multiplier: int = field(
        default=4,
        metadata={"help": "Candidate pool multiplier used to find successful trajectories."},
    )
    cld_capture_max_candidates: int = field(
        default=100,
        metadata={"help": "Maximum fixed candidate rollouts materialized per checkpoint."},
    )
    cld_kendall_every_steps: int = field(
        default=100,
        metadata={"help": "Log exact normalized Kendall retention at this interval."},
    )
    cld_log_gradient_norms: bool = field(
        default=False,
        metadata={
            "help": "Logs cld/grad_norm/{native_rl,token_weighted,order_weighted} at the "
            "cld_kendall_every_steps cadence. Costs 3 extra backward passes; leave off on VRAM-constrained runs."
        },
    )
    cld_kendall_eval_records_per_domain: int = field(
        default=1,
        metadata={"help": "Historical prompts decoded per domain after trainer evaluation."},
    )
    cld_memory_temperature: float = field(
        default=0.0,
        metadata={"help": "Deterministic temperature used to capture/evaluate trajectories."},
    )
    cld_every_steps: int = field(
        default=1,
        metadata={"help": "Compute CLD once every this many trainer compute-loss steps."},
    )
    cld_capture_only: bool = field(
        default=False,
        metadata={
            "help": "Capture and carry trajectories as usual but drop the alignment term: a "
            "sequential-RL baseline with measurable S_K. lambda_trajectory=0 also drops the memory."
        },
    )
    cld_memory_seed: int = field(
        default=42,
        metadata={"help": "Deterministic old-prompt reservoir/replay seed."},
    )
    cld_max_prompt_length: Optional[int] = field(
        default=None,
        metadata={"help": "Optional CLD-specific prompt truncation; defaults to max_prompt_length."},
    )
    cld_stage_id: Optional[str] = field(
        default=None,
        metadata={"help": "CRL-managed stage identity for exact resume semantics."},
    )
    init_adapter_path: Optional[str] = field(
        default="",
        metadata={
            "help": (
                "Optional PEFT adapter checkpoint used to initialize policy training. "
                "This warm-starts adapter weights only (not optimizer/scheduler state) "
                "and is used by the CLD multi-stage workflow."
            )
        },
    )
    cld_memory_path: Optional[str] = field(
        default=None,
        metadata={"help": "CRL-managed dcl_memory.json from a prior stage or same-stage resume."},
    )
    cld_kendall_only: bool = field(
        default=False,
        metadata={
            "help": "Skip training: load cld_memory_path's old_records (every domain retained "
            "before this checkpoint's own domain), re-decode each with the loaded model, and "
            "write the full-average trajectory-retention (S_K) score to cld_kendall_output. "
            "Used for a post-hoc/backfill S_K computation against an already-trained checkpoint."
        },
    )
    cld_kendall_output: Optional[str] = field(
        default=None,
        metadata={"help": "JSON output path for cld_kendall_only."},
    )
