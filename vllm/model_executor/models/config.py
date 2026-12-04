# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import TYPE_CHECKING

from vllm.logger import init_logger
from vllm.platforms import current_platform

if TYPE_CHECKING:
    from vllm.config import ModelConfig, VllmConfig


logger = init_logger(__name__)


class VerifyAndUpdateConfig:
    @staticmethod
    def verify_and_update_config(vllm_config: "VllmConfig") -> None:
        return

    @staticmethod
    def verify_and_update_model_config(model_config: "ModelConfig") -> None:
        return


class MistralLarge4ForCausalLM(VerifyAndUpdateConfig):
    @staticmethod
    def verify_and_update_config(vllm_config: "VllmConfig") -> None:
        # KV-sharing layers have no latent KV of their own for the new tokens,
        # so they cannot use the dense MHA prefill path; run all tokens through
        # sparse MQA.
        vllm_config.attention_config.sparse_mla_force_mqa = True

        # The direct A2A combine beats all-gather + reduce-scatter; PCP+DCP
        # only supports the latter.
        parallel_config = vllm_config.parallel_config
        if parallel_config.prefill_context_parallel_size == 1:
            parallel_config.set_dcp_defaults(comm_backend="a2a")

        # The checkpoint declares the latent KV cache precision; an explicit
        # `--kv-cache-dtype bfloat16` opts out of FP8.
        cache_config = vllm_config.cache_config
        text_config = vllm_config.model_config.hf_text_config
        if cache_config.cache_dtype == "auto" and getattr(
            text_config, "fp8_kv_cache", False
        ):
            if current_platform.is_rocm():
                # ROCm sparse MLA has no fp8_ds_mla layout; honor the flag
                # with the plain e4m3 latent cache of the AITER sparse kernel.
                cache_config.cache_dtype = "fp8"
                logger.info("Using fp8 kv-cache for Mistral Large 4 on ROCm")
            else:
                cache_config.cache_dtype = "fp8_ds_mla"
                logger.info("Using fp8_ds_mla kv-cache for Mistral Large 4")
        elif cache_config.cache_dtype == "bfloat16":
            cache_config.cache_dtype = "auto"


class PixtralForConditionalGenerationConfig(VerifyAndUpdateConfig):
    @staticmethod
    def verify_and_update_config(vllm_config: "VllmConfig") -> None:
        text_config = vllm_config.model_config.hf_text_config
        if getattr(text_config, "model_type", None) == "mistral_large_4":
            MistralLarge4ForCausalLM.verify_and_update_config(vllm_config)


class HybridAttentionMambaModelConfig(VerifyAndUpdateConfig):
    @classmethod
    def verify_and_update_config(cls, vllm_config: "VllmConfig") -> None:
        """Perform early validation and setup for hybrid attention/mamba models.

        Block size alignment with mamba page sizes is handled later by
        Platform.update_block_size_for_backend(), which runs after model
        layers are constructed and the attention backend is known.

        Args:
            vllm_config: vLLM Config

        """
        # Enable FULL_AND_PIECEWISE by default
        MambaModelConfig.verify_and_update_config(vllm_config)


class MambaModelConfig(VerifyAndUpdateConfig):
    @classmethod
    def verify_and_update_config(cls, vllm_config: "VllmConfig") -> None:
        """Enable FULL_AND_PIECEWISE cuda graph mode by default (required
        to get good performance for mamba layers in V1).

        Args:
            vllm_config: vLLM Config

        """
        model_config = vllm_config.model_config
        cache_config = vllm_config.cache_config

        if cache_config.enable_prefix_caching:
            # By default, mamba block size will be set to max_model_len (see
            # below). When enabling prefix caching, we align mamba block size
            # to the block size as the basic granularity for prefix caching.
            if cache_config.mamba_block_size is None:
                cache_config.mamba_block_size = cache_config.block_size
        elif cache_config.mamba_block_size is None:
            cache_config.mamba_block_size = model_config.max_model_len


class Qwen2ForProcessRewardModelConfig(VerifyAndUpdateConfig):
    @staticmethod
    def verify_and_update_model_config(model_config: "ModelConfig") -> None:
        pooler_config = model_config.pooler_config
        assert pooler_config is not None

        if pooler_config.step_tag_id is None:
            pooler_config.step_tag_id = 151651


class Qwen2ForRewardModelConfig(VerifyAndUpdateConfig):
    @staticmethod
    def verify_and_update_model_config(model_config: "ModelConfig") -> None:
        pooler_config = model_config.pooler_config
        assert pooler_config is not None

        if pooler_config.use_activation is None:
            pooler_config.use_activation = False


class Qwen3ForSequenceClassificationConfig(VerifyAndUpdateConfig):
    @staticmethod
    def verify_and_update_model_config(model_config: "ModelConfig") -> None:
        config = model_config.hf_config

        is_original_qwen3_reranker = getattr(
            config, "is_original_qwen3_reranker", False
        )

        if not is_original_qwen3_reranker:
            return

        tokens = getattr(config, "classifier_from_token", None)
        assert tokens is not None and len(tokens) == 2, (
            "Try loading the original Qwen3 Reranker?, see: "
            "https://github.com/vllm-project/vllm/tree/main/examples/pooling/score/qwen3_reranker_offline.py"
        )
        text_config = config.get_text_config()
        text_config.method = "from_2_way_softmax"
        text_config.classifier_from_token = tokens


class Qwen3VLForSequenceClassificationConfig(Qwen3ForSequenceClassificationConfig):
    pass


class Qwen3_5ForConditionalGenerationConfig(VerifyAndUpdateConfig):
    @staticmethod
    def verify_and_update_config(vllm_config: "VllmConfig") -> None:
        """Update mamba_ssm_cache_dtype for Qwen3.5 models when set to 'auto'
        (or not explicitly set), to the value specified in the HF config's
        mamba_ssm_dtype field. Warn if the user explicitly overrides it to a
        different value.
        """
        cache_config = vllm_config.cache_config
        hf_text_config = vllm_config.model_config.hf_text_config
        mamba_ssm_dtype = getattr(hf_text_config, "mamba_ssm_dtype", None)
        if cache_config.mamba_ssm_cache_dtype == "auto":
            if mamba_ssm_dtype is not None:
                cache_config.mamba_ssm_cache_dtype = mamba_ssm_dtype
        elif (
            mamba_ssm_dtype is not None
            and cache_config.mamba_ssm_cache_dtype != mamba_ssm_dtype
        ):
            logger.warning(
                "Qwen3.5 model specifies mamba_ssm_dtype='%s' in its config, "
                "but --mamba-ssm-cache-dtype='%s' was passed. "
                "Using the user-specified value.",
                mamba_ssm_dtype,
                cache_config.mamba_ssm_cache_dtype,
            )


class Qwen3_5ForCausalLMConfig(Qwen3_5ForConditionalGenerationConfig):
    @staticmethod
    def verify_and_update_config(vllm_config: "VllmConfig") -> None:
        Qwen3_5ForConditionalGenerationConfig.verify_and_update_config(vllm_config)

        # Text-only Qwen3.5 models use one-dimensional positions. Remove the
        # M-RoPE fields inherited from the multimodal configuration.
        hf_text_config = vllm_config.model_config.hf_text_config
        rope_parameters = getattr(hf_text_config, "rope_parameters", None)
        if rope_parameters is not None:
            rope_parameters.pop("mrope_section", None)
            rope_parameters.pop("mrope_interleaved", None)


def _strip_qwen4_exp_mrope(model_config: "ModelConfig") -> None:
    configs = {
        id(config): config
        for config in (
            getattr(model_config, "hf_config", None),
            model_config.hf_text_config,
        )
        if config is not None
    }
    for config in configs.values():
        rope_parameters = getattr(config, "rope_parameters", None)
        if rope_parameters is not None:
            rope_parameters.pop("mrope_section", None)
            rope_parameters.pop("mrope_interleaved", None)


class Qwen4ExpForConditionalGenerationConfig(Qwen3_5ForConditionalGenerationConfig):
    """Apply the Qwen3.5 hybrid-cache contract to Qwen4Exp."""

    @staticmethod
    def verify_and_update_config(vllm_config: "VllmConfig") -> None:
        from vllm.platforms import current_platform

        Qwen3_5ForConditionalGenerationConfig.verify_and_update_config(vllm_config)
        text_config = vllm_config.model_config.hf_text_config
        if text_config.hc_count <= 1:
            raise ValueError("Qwen4Exp requires hc_count > 1")
        parallel_config = vllm_config.parallel_config
        # MoE SP also enables HC SP without the explicit HC flag.
        if (
            current_platform.is_cuda_alike()
            and parallel_config.use_sequence_parallel_moe
            and parallel_config.pipeline_parallel_size != 1
        ):
            raise ValueError("Qwen4Exp MoE SP requires PP=1")

        uses_ple_or_qsa = bool(text_config.ple_layer_ids) or (
            getattr(text_config, "indexer_n_heads", None) is not None
        )
        if uses_ple_or_qsa and (
            parallel_config.enable_dbo or parallel_config.ubatch_size > 1
        ):
            raise NotImplementedError(
                "Qwen4Exp PLE/QSA does not support dual-batch overlap or microbatching"
            )
        multimodal_config = vllm_config.model_config.multimodal_config
        if multimodal_config is not None and multimodal_config.language_model_only:
            _strip_qwen4_exp_mrope(vllm_config.model_config)
        spec_config = vllm_config.speculative_config
        if spec_config is not None and spec_config.method not in {
            "mtp",
            "ngram",
            "ngram_gpu",
        }:
            raise NotImplementedError(
                "Qwen4Exp speculative decoding supports only its native MTP "
                "checkpoint and linear n-gram proposers"
            )


class Qwen4ExpForCausalLMConfig(Qwen4ExpForConditionalGenerationConfig):
    @staticmethod
    def verify_and_update_config(vllm_config: "VllmConfig") -> None:
        Qwen4ExpForConditionalGenerationConfig.verify_and_update_config(vllm_config)

        _strip_qwen4_exp_mrope(vllm_config.model_config)


class Qwen4ExpMTPConfig(Qwen4ExpForConditionalGenerationConfig):
    """Preserve MRoPE for a VL target and use 1D RoPE for a text target."""

    @staticmethod
    def verify_and_update_config(vllm_config: "VllmConfig") -> None:
        Qwen4ExpForConditionalGenerationConfig.verify_and_update_config(vllm_config)
        if hasattr(vllm_config.model_config.hf_config, "vision_config"):
            return
        _strip_qwen4_exp_mrope(vllm_config.model_config)


class ColQwen3_5Config(Qwen3_5ForConditionalGenerationConfig):
    """Apply the attention contract declared by a ColQwen3.5 checkpoint."""

    @staticmethod
    def verify_and_update_model_config(model_config: "ModelConfig") -> None:
        configs = {
            id(config): config
            for config in (
                model_config.hf_config,
                model_config.hf_text_config,
            )
        }
        declarations = [
            contract
            for config in configs.values()
            if (contract := getattr(config, "retrieval_attention_contract", None))
            is not None
        ]
        supported = {"causal", "bidirectional"}
        if not declarations:
            raise ValueError(
                "ColQwen3.5 checkpoints must declare "
                "retrieval_attention_contract as 'causal' or 'bidirectional'"
            )
        if (
            any(not isinstance(contract, str) for contract in declarations)
            or any(contract not in supported for contract in declarations)
            or len(set(declarations)) != 1
        ):
            raise ValueError(
                "unsupported or conflicting ColQwen3.5 "
                f"retrieval_attention_contract declarations: {declarations!r}"
            )
        is_causal = declarations[0] == "causal"
        for config in configs.values():
            config.is_causal = is_causal


class D3ForSequenceClassificationConfig(Qwen3_5ForConditionalGenerationConfig):
    """Apply the contract declared by a Decision 3.0 `decision_config.json`."""

    @staticmethod
    def verify_and_update_model_config(model_config: "ModelConfig") -> None:
        hf_config = model_config.hf_config
        decision = getattr(hf_config, "decision_config", None)
        if not isinstance(decision, dict):
            raise ValueError("Decision 3.0 checkpoints need a decision_config.json")
        if decision.get("format_version") != 1:
            raise ValueError(
                "unsupported decision_config.json format_version "
                f"{decision.get('format_version')!r}; vLLM reads version 1"
            )
        if decision.get("pooling", "last") != "last":
            raise ValueError(
                f"unsupported decision_config.json pooling {decision['pooling']!r}"
            )
        attention_mode = decision.get("attention_mode", "causal")
        if attention_mode not in ("causal", "noncausal_full_attention"):
            raise ValueError(
                f"unsupported decision_config.json attention_mode {attention_mode!r}"
            )
        codes = decision.get("codes")
        token_ids = decision.get("token_ids")
        if not codes or not isinstance(token_ids, list) or len(codes) != len(token_ids):
            raise ValueError(
                "decision_config.json must list one token id per answer code"
            )

        # The full attention layers read the whole prompt in both directions;
        # the Gated DeltaNet layers stay causal.
        is_causal = attention_mode == "causal"
        for config in {
            id(config): config for config in (hf_config, model_config.hf_text_config)
        }.values():
            config.is_causal = is_causal
        # One readout row per answer code.
        hf_config.id2label = dict(enumerate(codes))

        # Probabilities only exist over a question's own options, so the head
        # returns raw code logits unless activation is requested.
        pooler_config = model_config.pooler_config
        assert pooler_config is not None
        if pooler_config.use_activation is None:
            pooler_config.use_activation = False


class Qwen3_5ForSlotDecisionConfig(Qwen3_5ForConditionalGenerationConfig):
    @staticmethod
    def verify_and_update_model_config(model_config: "ModelConfig") -> None:
        hf_config = model_config.hf_config
        overrides = getattr(hf_config, "modeling_overrides", None)
        served = {
            "attention": {
                "full_attention": "block_bidirectional",
                "linear_attention": "causal",
            },
            "readout": "slot_lm",
        }
        found = dict(overrides) if isinstance(overrides, dict) else {}
        # head_dim sizes the learned "head" readout, which vLLM does not serve.
        found.pop("head_dim", None)
        n_slots = found.pop("n_slots", 256)
        if found != served or type(n_slots) is not int or not 1 <= n_slots <= 256:
            raise ValueError(
                f"unsupported modeling_overrides {overrides!r}; vLLM serves "
                f"{served} with 1 to 256 n_slots"
            )
        # The slot read needs the fp32 LM head; an explicit head_dtype wins.
        if getattr(hf_config, "head_dtype", None) is None:
            hf_config.head_dtype = "float32"
        # The checkpoints are trained on prompts of up to 16,384 tokens, far
        # below max_position_embeddings. Each prompt is prefilled in one step,
        # so the default step budget follows this length.
        if model_config.original_max_model_len is None:
            model_config.max_model_len = min(model_config.max_model_len, 16384)

    @staticmethod
    def verify_and_update_config(vllm_config: "VllmConfig") -> None:
        from vllm.v1.attention.backends.registry import AttentionBackendEnum

        Qwen3_5ForConditionalGenerationConfig.verify_and_update_config(vllm_config)
        model_config = vllm_config.model_config
        cache_config = vllm_config.cache_config
        scheduler_config = vllm_config.scheduler_config
        prefix_lm = "vllm.v1.core.sched.prefix_lm_scheduler.PrefixLM"
        prefix_lm_schedulers = (f"{prefix_lm}Scheduler", f"{prefix_lm}AsyncScheduler")
        if cache_config.enable_prefix_caching:
            from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn

            _, gdn = qwen_gdn_linear_attn._resolve_gdn_prefill_backend(vllm_config)
            if gdn != "flashinfer":
                logger.info(
                    "Disabling prefix caching for %s: the %s GDN prefill backend "
                    "exports no mid-prefill Mamba states, which prefix caching "
                    "needs when each prompt is prefilled in one step",
                    model_config.architecture,
                    gdn,
                )
                cache_config.enable_prefix_caching = False
        unsupported = {
            "KV transfer connectors": vllm_config.kv_transfer_config,
            "--kv-offloading-size": cache_config.kv_offloading_size is not None,
            "speculative decoding": vllm_config.speculative_config,
            "context parallelism": (
                vllm_config.parallel_config.prefill_context_parallel_size > 1
                or vllm_config.parallel_config.decode_context_parallel_size > 1
            ),
            "micro-batching": vllm_config.parallel_config.use_ubatching,
            "--prefix-match-unit": (
                cache_config.enable_prefix_caching and cache_config.prefix_match_unit
            ),
            "--scheduler-cls": (
                scheduler_config.scheduler_cls not in (None, *prefix_lm_schedulers)
            ),
        }
        if features := [name for name, enabled in unsupported.items() if enabled]:
            raise ValueError(
                f"{model_config.architecture} does not support {', '.join(features)}"
            )

        # Triton attention applies the PrefixLM ranges to every request. A
        # per-kind backend wins over the global one, as in the selector.
        attention_config = vllm_config.attention_config
        if attention_config.backend is None:
            attention_config.backend = AttentionBackendEnum.TRITON_ATTN
        backend = attention_config.backend_per_kind.get(
            "full_attention", attention_config.backend
        )
        if backend != AttentionBackendEnum.TRITON_ATTN:
            raise ValueError(
                f"{model_config.architecture} needs the TRITON_ATTN attention "
                f"backend for full attention, not {backend.name}"
            )

        # Each prompt is prefilled from its cache hit in one step, or waits.
        # PrefixLMScheduler also reads streamed requests causally.
        scheduler_config.enable_chunked_prefill = False
        scheduler_config.scheduler_cls = prefix_lm_schedulers[0]
        scheduler_config.long_prefill_token_threshold = 0
        # As EngineArgs does with chunked prefill off, raise the step budget to
        # --max-model-len so a full prompt fits in one step.
        if scheduler_config.max_num_batched_tokens < model_config.max_model_len:
            logger.info(
                "Raising max_num_batched_tokens from %d to %d: %s prefills each "
                "prompt in one step",
                scheduler_config.max_num_batched_tokens,
                model_config.max_model_len,
                model_config.architecture,
            )
            scheduler_config.max_num_batched_tokens = model_config.max_model_len
        scheduled = scheduler_config.max_num_scheduled_tokens
        if scheduled is not None and scheduled < model_config.max_model_len:
            raise ValueError(
                f"{model_config.architecture} prefills each prompt in one step, "
                f"so --max-num-scheduled-tokens ({scheduled}) must be at least "
                f"--max-model-len ({model_config.max_model_len})"
            )


class VoyageQwen3BidirectionalEmbedModelConfig(VerifyAndUpdateConfig):
    @staticmethod
    def verify_and_update_model_config(model_config: "ModelConfig") -> None:
        model_config.hf_config.is_causal = False
        model_config.hf_config.embedding_size = model_config.hf_config.num_labels


MODELS_CONFIG_MAP: dict[str, type[VerifyAndUpdateConfig]] = {
    "ColQwen3_5": ColQwen3_5Config,
    "D3ForSequenceClassification": D3ForSequenceClassificationConfig,
    "PixtralForConditionalGeneration": PixtralForConditionalGenerationConfig,
    "Qwen2ForProcessRewardModel": Qwen2ForProcessRewardModelConfig,
    "Qwen2ForRewardModel": Qwen2ForRewardModelConfig,
    "Qwen3ForSequenceClassification": Qwen3ForSequenceClassificationConfig,
    "Qwen3VLForSequenceClassification": Qwen3VLForSequenceClassificationConfig,
    "Qwen3_5ForCausalLM": Qwen3_5ForCausalLMConfig,
    "Qwen3_5ForConditionalGeneration": Qwen3_5ForConditionalGenerationConfig,
    "Qwen3_5ForSlotDecision": Qwen3_5ForSlotDecisionConfig,
    "Qwen3_5MoeForCausalLM": Qwen3_5ForCausalLMConfig,
    "Qwen3_5MoeForConditionalGeneration": Qwen3_5ForConditionalGenerationConfig,
    "Qwen4ExpForCausalLM": Qwen4ExpForCausalLMConfig,
    "Qwen4ExpForConditionalGeneration": (Qwen4ExpForConditionalGenerationConfig),
    "Qwen4ExpMTP": Qwen4ExpMTPConfig,
    "VoyageQwen3BidirectionalEmbedModel": VoyageQwen3BidirectionalEmbedModelConfig,
}


def register_model_config(
    architecture: str, config_cls: type[VerifyAndUpdateConfig]
) -> None:
    """Register the config hook of an architecture (e.g. from a plugin), as
    `MODELS_CONFIG_MAP` does for in-tree models. Like
    `ModelRegistry.register_model`, a later registration overwrites an earlier
    one; replacing a different hook logs a warning."""
    existing = MODELS_CONFIG_MAP.get(architecture)
    if existing is not None and existing is not config_cls:
        logger.warning(
            "Architecture %s already has the config hook %s, and it will be "
            "overwritten by %s.",
            architecture,
            existing.__name__,
            config_cls.__name__,
        )
    MODELS_CONFIG_MAP[architecture] = config_cls
