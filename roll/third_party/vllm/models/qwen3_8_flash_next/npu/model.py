# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inference-only Qwen3.8-Flash-Next model."""

import inspect
import os
from collections.abc import Iterable
from itertools import islice

import torch
from torch import nn

from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.distributed import get_pp_group
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
    QwenGatedDeltaNetAttention,
)
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateCopyFunc,
    MambaStateCopyFuncCalculator,
    MambaStateDtypeCalculator,
    MambaStateShapeCalculator,
)

try:  # the CUDA fork renames this alias; vllm-ascend 0.23 only ships the mapping form
    from vllm.model_executor.layers.mamba.mamba_utils import (
        MambaStateCopyFuncsByType as _MambaStateCopyFuncsByType,
    )

    MambaStateCopyFuncsByType = _MambaStateCopyFuncsByType
except ImportError:  # pragma: no cover - backend-specific alias
    from typing import Dict

    MambaStateCopyFuncsByType = Dict[str, MambaStateCopyFunc]
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.models.interfaces import (
    HasInnerState,
    IsHybrid,
    MixtureOfExperts,
    MultiModalEmbeddings,
    SupportsLoRA,
    SupportsMRoPE,
    SupportsPP,
    _require_is_multimodal,
)
from vllm.model_executor.models.qwen3_5 import (
    Qwen3_5ForConditionalGeneration,
    Qwen3_5Model,
)
from vllm.model_executor.models.qwen3_next import (
    Qwen3NextAttention,
    Qwen3NextMLP,
    Qwen3NextSparseMoeBlock,
)
from vllm.model_executor.models.qwen3_vl import (
    Qwen3_VisionTransformer,
    Qwen3VLDummyInputsBuilder,
    Qwen3VLMultiModalProcessor,
    Qwen3VLProcessingInfo,
)
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    StageMissingLayer,
    WeightsMapper,
    _merge_multimodal_embeddings,
    extract_layer_index,
    make_empty_intermediate_tensors_factory,
    make_layers,
    maybe_prefix,
)

try:  # newer vLLM merges shared-expert weights into the fused expert params
    from vllm.model_executor.models.utils import maybe_fuse_shared_experts
except ImportError:  # pragma: no cover - vllm-ascend 0.23 ships no such helper

    def maybe_fuse_shared_experts(weights, *, n_routed_experts, n_shared_experts, ckpt_prefix):
        """Fallback: keep the checkpoint's shared-expert tensors untouched.

        The Ascend MoE block loads them separately, so no fusion is applied and
        every weight name keeps its checkpoint spelling.
        """
        del n_routed_experts, n_shared_experts, ckpt_prefix
        return weights
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import MultiModalFeatureSpec
from vllm.sequence import IntermediateTensors
from vllm.tokenizers.registry import cached_tokenizer_from_config
from vllm.transformers_utils.configs.qwen3_8_flash_next import (
    Qwen3_8FlashNextTextConfig,
)
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.kv_cache_interface import MambaSpec

from ..config import Qwen3_8FlashNextConfig
from .hyperconnection import GatedResidual, HyperConnectionConfig
from .low_latency_gemm import enable_qwen38next_low_latency_gemm
from .ple_layer import Qwen3_8FlashNextPLELayer
from .qsa import Qwen3_8FlashNextQSAAttention


def without_modelopt_fp4(
    quant_config: QuantizationConfig | None,
) -> QuantizationConfig | None:
    """Return ``None`` for weights excluded from Qwen3.8-Flash-Next ModelOpt-FP4."""

    if quant_config is not None and quant_config.get_name() == "modelopt_fp4":
        return None
    return quant_config


def _remap_qsa_cache_scale_name(
    name: str,
    qsa_layer_ids: frozenset[int],
) -> str:
    """Map serialized main-cache scales onto the merged QSA owner.

    Regular attention keeps cache scales below its ``attn`` child. QSA owns
    that cache directly, so only QSA layers need the final path component
    moved to the owner's persistent ``_k_scale``/``_v_scale`` buffers.
    """

    scale_suffixes = {
        "k_proj.k_scale": "_k_scale",
        "k_proj.output_scale": "_k_scale",
        "attn.k_scale": "_k_scale",
        "attn._k_scale": "_k_scale",
        "k_scale": "_k_scale",
        "_k_scale": "_k_scale",
        "v_proj.v_scale": "_v_scale",
        "v_proj.output_scale": "_v_scale",
        "attn.v_scale": "_v_scale",
        "attn._v_scale": "_v_scale",
        "v_scale": "_v_scale",
        "_v_scale": "_v_scale",
    }
    for layer_id in qsa_layer_ids:
        marker = f"layers.{layer_id}.self_attn."
        marker_start = name.find(marker)
        if marker_start < 0 or (marker_start > 0 and name[marker_start - 1] != "."):
            continue
        suffix = name[marker_start + len(marker) :]
        mapped_suffix = scale_suffixes.get(suffix)
        if mapped_suffix is not None:
            return f"{name[: marker_start + len(marker)]}{mapped_suffix}"
    return name


_PASS_INDEX = 0


def _dump_path(dump_dir: str, name: str, rank_tag: int | None = None) -> str:
    """Dump file path tagged with the forward pass and TP rank.

    Each process runs a profile pass before the real one, and every pass fires
    the same hooks; without the tags the files overwrite each other and stage
    tensors from different passes get compared.
    """
    suffix = "" if rank_tag is None else f".tp{rank_tag}"
    return os.path.join(dump_dir, f"p{_PASS_INDEX}-{name}{suffix}.pt")


_QWEN38_FLASH_NEXT_IGNORED_MISSING_SUFFIXES = [
    ".bias",
    "_bias",
    ".k_scale",
    "_k_scale",
    ".v_scale",
    "_v_scale",
    "_weight_scale",
    "_input_scale",
]

# The checkpoint keeps down and injection projections separate; runtime packs
# them into adjacent logical shards of one MergedColumnParallelLinear. vLLM's
# `orig_to_new_stacked` mapper does that on CUDA; vllm-ascend 0.23 has no such
# option, so the merge happens in a generator before the loader runs.
_HC_STACKED_TARGET = "hyper_connection.input_mix_weight_down_block_inject.weight"
_HC_STACKED_SOURCES = (
    "hyper_connection.input_mix_weight_down.weight",
    "hyper_connection.block_inject_weight.weight",
)

# Checkpoint stores these projections as separate tensors. vLLM 0.23's
# `AutoWeightsLoader` no longer consumes `packed_modules_mapping`, so the shards
# are concatenated here and handed over as one "already fused on disk" tensor;
# both `QKVParallelLinear.weight_loader` and
# `MergedColumnParallelLinear.weight_loader` slice that form themselves under TP.
_PACKED_SPLIT_TARGETS = {
    "in_proj_qkvz": ("in_proj_qkv", "in_proj_z"),
    "in_proj_ba": ("in_proj_b", "in_proj_a"),
    "qkv_proj": ("q_proj", "k_proj", "v_proj"),
    "gate_up_proj": ("gate_proj", "up_proj"),
}
_SHARD_TO_TARGET = {
    shard: (target, index)
    for target, shards in _PACKED_SPLIT_TARGETS.items()
    for index, shard in enumerate(shards)
}


def _fuse_packed_splits(weights):
    """Concat checkpoint-separated projections into their fused runtime params."""

    pending: dict[str, list[torch.Tensor | None]] = {}
    for name, tensor in weights:
        *scope, leaf = name.split(".")
        if len(scope) < 2 or "experts" in scope:
            yield name, tensor
            continue
        entry = _SHARD_TO_TARGET.get(scope[-1])
        if entry is None:
            yield name, tensor
            continue
        target, index = entry
        fused = ".".join([*scope[:-1], target, leaf])
        parts = pending.setdefault(fused, [None] * len(_PACKED_SPLIT_TARGETS[target]))
        parts[index] = tensor
        if all(part is not None for part in parts):
            pending.pop(fused)
            yield fused, torch.cat(parts, dim=0)  # type: ignore[arg-type]
    for fused, parts in pending.items():
        missing = [i for i, part in enumerate(parts) if part is None]
        if missing:
            raise ValueError(f"packed merge is missing shards {missing} for {fused}")
        yield fused, torch.cat(parts, dim=0)  # type: ignore[arg-type]


def _merge_hc_stacked(weights):
    """Concat down + block-inject into the fused HC input-mix weight."""

    pending: dict[str, list[torch.Tensor]] = {}
    for name, tensor in weights:
        source = next((s for s in _HC_STACKED_SOURCES if name.endswith(s)), None)
        if source is None:
            yield name, tensor
            continue
        target = name[: -len(source)] + _HC_STACKED_TARGET
        pending.setdefault(target, [None, None])  # type: ignore[list-item]
        pending[target][_HC_STACKED_SOURCES.index(source)] = tensor
    for target, parts in pending.items():
        down, inject = parts
        if down is None or inject is None:
            raise ValueError(f"HC stacked merge is missing a shard for {target}")
        rows = down.shape[0] + inject.shape[0]
        pad = (-rows) % 16
        merged = [down, inject]
        if pad:
            merged.append(down.new_zeros((pad, down.shape[1]))
                          .to(down.dtype))
        yield target, torch.cat(merged, dim=0)


def _bind_norm_gated_activation(norm: nn.Module, activation: str) -> None:
    """Execute RMSNormGated with the activation this checkpoint specifies.

    vllm-ascend swaps RMSNormGated for AscendRMSNormGated, whose forward_oot
    feeds the fused triton kernel; that kernel hardcodes ``x * z * sigmoid(z)``
    (silu) and never reads ``self.activation``. This model's bounded-sigmoid
    gate therefore has to run the plain torch formulation instead.
    """
    import types

    from vllm.model_executor.layers.layernorm import RMSNormGated

    def _forward(self, x, z=None):
        return RMSNormGated.forward_static(
            x,
            z,
            self.weight,
            self.eps,
            x.dtype,
            group_size=self.group_size,
            norm_before_gate=self.norm_before_gate,
            activation=self.activation,
        )

    norm.activation = activation
    norm.forward = types.MethodType(_forward, norm)


class Qwen3_8FlashNextSparseMoeBlock(Qwen3NextSparseMoeBlock):
    """Qwen3Next MoE with Qwen3.8-Flash-Next HC validation."""

    def __init__(self, vllm_config: VllmConfig, prefix: str = "") -> None:
        parallel_config = vllm_config.parallel_config
        if parallel_config.use_sequence_parallel_moe:
            raise NotImplementedError(
                "Qwen3.8-Flash-Next HC does not support sequence-parallel MoE"
            )
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        config = vllm_config.model_config.hf_text_config
        self.n_shared_experts = int(config.shared_expert_intermediate_size > 0)


class Qwen3_8FlashNextDecoderLayer(nn.Module):
    def __init__(
        self,
        vllm_config: VllmConfig,
        layer_type: str,
        prefix: str = "",
    ) -> None:
        super().__init__()
        config: Qwen3_8FlashNextTextConfig = vllm_config.model_config.hf_text_config
        model_config = vllm_config.model_config
        cache_config = vllm_config.cache_config
        quant_config = vllm_config.quant_config

        self.config = config
        self.layer_type = layer_type
        self.layer_idx = extract_layer_index(prefix)
        if vllm_config.parallel_config.use_sequence_parallel_moe:
            raise NotImplementedError(
                "Qwen3.8-Flash-Next HC does not support sequence-parallel MoE"
            )
        self.ple: Qwen3_8FlashNextPLELayer | None = None
        ple_layer_ids = config.ple_layer_ids
        if (self.layer_idx + 1) in ple_layer_ids:
            ple_layer_ids_sorted = sorted(set(ple_layer_ids))
            ple_dense_layer_id_map = {
                abs_id: idx for idx, abs_id in enumerate(ple_layer_ids_sorted)
            }
            ple_dense_layer_id = ple_dense_layer_id_map[self.layer_idx + 1]
            self.ple = Qwen3_8FlashNextPLELayer(
                config,
                vllm_config=vllm_config,
                layer_idx=self.layer_idx,
                ple_dense_layer_id=ple_dense_layer_id,
                prefix=f"{prefix}.ple",
            )

        if layer_type == "linear_attention":
            self.linear_attn = QwenGatedDeltaNetAttention(
                config,
                vllm_config=vllm_config,
                prefix=f"{prefix}.linear_attn",
                gqa_interleaved_layout=False,
            )
            # vLLM's GDN ctor does getattr(config, "output_gate_type", "silu").
            # On Ascend the norm module is AscendRMSNormGated, whose fused
            # kernel ignores that attribute and always applies silu, so bind
            # the formulation ourselves before the first forward.
            gate_type = getattr(config, "output_gate_type", None) or "sigmoid"
            if gate_type == "swish":
                gate_type = "silu"
            assert self.linear_attn.norm.norm_before_gate is True
            _bind_norm_gated_activation(self.linear_attn.norm, gate_type)
            if os.environ.get("QWEN38_NPU_TRACE") == "1" and self.layer_idx == 0:
                attn = self.linear_attn
                print(
                    "TRACE gdn: "
                    f"cfg_output_gate_type={getattr(config, 'output_gate_type', '<absent>')} "
                    f"norm_activation={getattr(getattr(attn, 'norm', None), 'activation', '?')} "
                    f"conv_activation={getattr(attn, 'activation', '?')} "
                    f"conv_kernel={tuple(attn.conv1d.weight.shape)} "
                    f"A_log={tuple(attn.A_log.shape)} dt_bias={tuple(attn.dt_bias.shape)} "
                    f"num_k_heads={attn.num_k_heads} num_v_heads={attn.num_v_heads} "
                    f"head_k={attn.head_k_dim} head_v={attn.head_v_dim}",
                    flush=True,
                )
            self._linear_attn_writes_output = "output" in inspect.signature(
                self.linear_attn.forward
            ).parameters
            gdn_dump_layers = os.environ.get("QWEN38_NPU_DUMP_GDN_LAYERS")
            wanted_gdn = (
                {int(v) for v in gdn_dump_layers.split(",") if v.strip()} if gdn_dump_layers else {0}
            )
            if os.environ.get("QWEN38_NPU_DUMP") and self.layer_idx in wanted_gdn:
                dump_dir = os.environ["QWEN38_NPU_DUMP"]
                from vllm.distributed import get_tensor_model_parallel_rank

                rank_tag = get_tensor_model_parallel_rank()
                layer_tag = self.layer_idx

                def _save_stage(name):
                    def hook(_module, _args, result):
                        value = result[0] if isinstance(result, tuple) else result
                        torch.save(
                            value.detach().to("cpu", torch.bfloat16),
                            _dump_path(dump_dir, f"ours-gdn-L{layer_tag}-{name}", rank_tag),
                        )

                    return hook

                for stage_name in ("in_proj_qkvz", "in_proj_ba", "conv1d",
                                   "norm", "out_proj"):
                    child = getattr(self.linear_attn, stage_name, None)
                    if child is not None:
                        child.register_forward_hook(_save_stage(stage_name))
                if self.linear_attn.norm is not None:
                    def _norm_inputs(_module, args, kwargs):
                        core = args[0] if args else kwargs.get("x")
                        gate = args[1] if len(args) > 1 else kwargs.get("z")
                        if core is not None:
                            torch.save(
                                core.detach().to("cpu", torch.bfloat16),
                                _dump_path(dump_dir, f"ours-gdn-L{layer_tag}-core_pre_norm", rank_tag),
                            )
                        if gate is not None:
                            torch.save(
                                gate.detach().to("cpu", torch.bfloat16),
                                _dump_path(dump_dir, f"ours-gdn-L{layer_tag}-gate_z", rank_tag),
                            )

                    self.linear_attn.norm.register_forward_pre_hook(
                        _norm_inputs, with_kwargs=True
                    )
                print(
                    f"TRACE gdn children (L{layer_tag}): "
                    + ", ".join(n for n, _ in self.linear_attn.named_children()),
                    flush=True,
                )
        elif layer_type == "full_attention":
            use_qsa = getattr(config, "indexer_n_heads", None) is not None
            if not use_qsa:
                self.self_attn = Qwen3NextAttention(
                    config,
                    model_config=model_config,
                    cache_config=cache_config,
                    quant_config=quant_config,
                    prefix=f"{prefix}.self_attn",
                )
            else:
                self.self_attn = Qwen3_8FlashNextQSAAttention(
                    vllm_config=vllm_config,
                    config=config,
                    layer_id=self.layer_idx,
                    quant_config=quant_config,
                    prefix=f"{prefix}.self_attn",
                )
        else:
            raise ValueError(f"Invalid layer_type {layer_type}")

        mlp_only_layers = getattr(config, "mlp_only_layers", [])
        num_experts = getattr(config, "num_experts", 0) or 0
        absolute_layer_id = self.layer_idx + 1
        is_moe_layer = self.layer_idx not in mlp_only_layers and (
            num_experts > 0 and absolute_layer_id % config.decoder_sparse_step == 0
        )
        if is_moe_layer:
            self.mlp = Qwen3_8FlashNextSparseMoeBlock(
                vllm_config=vllm_config, prefix=f"{prefix}.mlp"
            )
        else:
            self.mlp = Qwen3NextMLP(
                hidden_size=config.hidden_size,
                intermediate_size=config.intermediate_size,
                hidden_act=config.hidden_act,
                quant_config=quant_config,
                prefix=f"{prefix}.mlp",
            )

        hc_config = HyperConnectionConfig(
            hc_count=config.hc_count,
            hidden_size=config.hidden_size,
            params_dtype=torch.bfloat16,
            hc_lowrank=config.hc_lowrank,
            rms_norm_eps=config.rms_norm_eps,
            hc_per_branch_norm=True,
        )
        self.attn_hyper_connection = GatedResidual(
            hc_config,
            prefix=maybe_prefix(prefix, "attn_hyper_connection"),
        )
        self.mlp_hyper_connection = GatedResidual(
            hc_config,
            prefix=maybe_prefix(prefix, "mlp_hyper_connection"),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        prev_block_output: torch.Tensor | None,
        prev_injection: torch.Tensor | None,
        positions: torch.Tensor,
        *,
        input_ids: torch.Tensor | None,
        query_start_loc: torch.Tensor | None,
        ngram_context: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        attn_hc = self.attn_hyper_connection
        if self.ple is not None:
            # PLE adds directly to the multi-stream state, so pending HC state
            # must be materialized before the addition.
            if prev_block_output is not None and prev_injection is not None:
                hidden_states = attn_hc.combine(
                    hidden_states, prev_block_output, prev_injection
                )
                prev_block_output = prev_injection = None

            if input_ids is not None and os.environ.get("QWEN38_NPU_NO_PLE") != "1":
                if query_start_loc is None or ngram_context is None:
                    raise RuntimeError("PLE inputs were not prepared")
                ple_dump = os.environ.get("QWEN38_NPU_DUMP")
                if ple_dump:
                    torch.save(
                        {
                            "input_ids": input_ids.detach().to("cpu"),
                            "ngram_context": ngram_context.detach().to("cpu"),
                            "query_start_loc": query_start_loc.detach().to("cpu"),
                            "positions": positions.detach().to("cpu"),
                            "stream_std": float(hidden_states.float().std()),
                        },
                        _dump_path(ple_dump, "ours-ple-inputs"),
                    )
                hidden_states = hidden_states + self.ple(
                    hidden_states,
                    input_ids,
                    query_start_loc,
                    ngram_context,
                )
            elif (os.environ.get("QWEN38_NPU_NO_PLE") != "1"
                  and (query_start_loc is not None or ngram_context is not None)):
                raise RuntimeError("PLE needs raw input tokens")

        # Fuse a pending combine with this HC module's mix when possible.
        if prev_block_output is not None and prev_injection is not None:
            hidden_states, block_input, injection = attn_hc.combine_and_mix(
                hidden_states, prev_block_output, prev_injection
            )
        else:
            hidden_states, block_input, injection = attn_hc.mix(hidden_states)

        if self.layer_type == "linear_attention":
            # vllm-ascend's GDN writes into a caller-provided buffer instead of
            # returning a tensor; the CUDA implementation returns one.
            if self._linear_attn_writes_output:
                attn_out = torch.empty_like(block_input)
                self.linear_attn(hidden_states=block_input, output=attn_out)
            else:
                attn_out = self.linear_attn(hidden_states=block_input)
        elif self.layer_type == "full_attention":
            attn_out = self.self_attn(
                hidden_states=block_input,
                positions=positions,
            )
        else:
            raise ValueError("Invalid layer_type")

        if os.environ.get("QWEN38_NPU_TRACE") == "1" and self.layer_idx == 0:
            print(
                f"TRACE layer0 stages: "
                f"block_input(std={block_input.std().item():.4f},"
                f"absmax={block_input.abs().max().item():.4f}) "
                f"attn_out(std={attn_out.std().item():.4f},"
                f"absmax={attn_out.abs().max().item():.4f})",
                flush=True,
            )
            dump = os.environ.get("QWEN38_NPU_DUMP")
            if dump:
                os.makedirs(dump, exist_ok=True)
                torch.save(block_input.detach().to("cpu", torch.bfloat16),
                           _dump_path(dump, "ours-l0-block_input"))
                torch.save(attn_out.detach().to("cpu", torch.bfloat16),
                           _dump_path(dump, "ours-l0-attn_out"))

        mlp_hc = self.mlp_hyper_connection
        hidden_states, block_input, injection = mlp_hc.combine_and_mix(
            hidden_states, attn_out, injection
        )
        dump_l0 = os.environ.get("QWEN38_NPU_DUMP") and self.layer_idx == 0
        if dump_l0:
            torch.save(block_input.detach().to("cpu", torch.bfloat16),
                       _dump_path(os.environ["QWEN38_NPU_DUMP"], "ours-l0-mlp_in"))
        if os.environ.get("QWEN38_NPU_SYNC") == "1":
            torch.npu.synchronize()
        mlp_out = self.mlp(block_input)
        if os.environ.get("QWEN38_NPU_SYNC") == "1":
            torch.npu.synchronize()
        if os.environ.get("QWEN38_NPU_TRACE") == "1" and self.layer_idx == 0:
            scale = (
                float((2.0 * torch.sigmoid(injection.float() / 4)).mean())
                if injection is not None
                else float("nan")
            )
            print(
                f"TRACE layer0 mlp_out: std={mlp_out.std().item():.4f} "
                f"absmax={mlp_out.abs().max().item():.4f} inj_scale={scale:.4f}",
                flush=True,
            )
        if dump_l0:
            torch.save(mlp_out.detach().to("cpu", torch.bfloat16),
                       _dump_path(os.environ["QWEN38_NPU_DUMP"], "ours-l0-mlp_out"))
        return hidden_states, mlp_out, injection


class Qwen3_8FlashNextMixtureOfExperts(MixtureOfExperts):
    """Expose Qwen3.8-Flash-Next routed experts through vLLM's EPLB protocol."""

    def set_moe_parameters(self, layers: Iterable[nn.Module]) -> None:
        self.moe_layers = []
        self.moe_mlp_layers = []
        example_moe = None
        for layer in layers:
            if isinstance(layer, Qwen3_8FlashNextDecoderLayer) and isinstance(
                layer.mlp, Qwen3_8FlashNextSparseMoeBlock
            ):
                example_moe = layer.mlp
                self.moe_mlp_layers.append(layer.mlp)
                self.moe_layers.append(layer.mlp.experts)

        self.num_moe_layers = len(self.moe_layers)
        if example_moe is None:
            self.num_expert_groups = 0
            self.num_shared_experts = 0
            self.num_logical_experts = 0
            self.num_physical_experts = 0
            self.num_local_physical_experts = 0
            self.num_routed_experts = 0
            self.num_redundant_experts = 0
            return

        self.num_expert_groups = 1
        self.num_shared_experts = example_moe.n_shared_experts
        self.num_logical_experts = example_moe.n_logical_experts
        self.num_physical_experts = example_moe.n_physical_experts
        self.num_local_physical_experts = example_moe.n_local_physical_experts
        self.num_routed_experts = example_moe.n_routed_experts
        self.num_redundant_experts = example_moe.n_redundant_experts

    def update_physical_experts_metadata(
        self,
        num_physical_experts: int,
        num_local_physical_experts: int,
    ) -> None:
        assert self.num_local_physical_experts == num_local_physical_experts
        self.num_physical_experts = num_physical_experts
        self.num_local_physical_experts = num_local_physical_experts
        self.num_redundant_experts = num_physical_experts - self.num_logical_experts
        for moe in self.moe_mlp_layers:
            moe.n_physical_experts = num_physical_experts
            moe.n_local_physical_experts = num_local_physical_experts
            moe.n_redundant_experts = self.num_redundant_experts
            moe.experts.update_expert_map()


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": -1,
        "intermediate_tensors": 0,
        "inputs_embeds": 0,
        "query_start_loc": 0,
        "ngram_context": 0,
        "deepstack_input_embeds": 0,
    }
)
class Qwen3_8FlashNextModel(nn.Module):
    # The CUDA fork hangs this mapper off `Qwen3_5Model`; in vllm-ascend 0.23 it
    # lives on the ForCausalLM class (or absent), so pick whichever exists and
    # fall back to an empty mapper.
    hf_to_vllm_mapper = next(
        (
            mapper
            for mapper in (
                getattr(Qwen3_5Model, "hf_to_vllm_mapper", None),
                getattr(Qwen3_5ForConditionalGeneration, "hf_to_vllm_mapper", None),
            )
            if mapper is not None
        ),
        WeightsMapper(),
    )

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config: Qwen3_8FlashNextTextConfig = vllm_config.model_config.hf_text_config
        self.config = config
        self.num_redundant_experts = (
            vllm_config.parallel_config.eplb_config.num_redundant_experts
        )
        self.vocab_size = config.vocab_size
        self._qsa_layer_ids = frozenset(
            layer_idx
            for layer_idx, layer_type in enumerate(config.layer_types)
            if layer_type == "full_attention"
            and getattr(config, "indexer_n_heads", None) is not None
        )
        self.embed_tokens = VocabParallelEmbedding(self.vocab_size, config.hidden_size)

        def get_layer(prefix: str) -> Qwen3_8FlashNextDecoderLayer:
            layer_idx = extract_layer_index(prefix)
            return Qwen3_8FlashNextDecoderLayer(
                vllm_config,
                layer_type=config.layer_types[layer_idx],
                prefix=prefix,
            )

        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers, get_layer, prefix=f"{prefix}.layers"
        )
        intermediate_size = config.hidden_size * config.hc_count
        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states"], intermediate_size
        )

        self.hyper_connection_mixer: GatedResidual | None
        if get_pp_group().is_last_rank:
            hc_config = HyperConnectionConfig(
                hc_count=config.hc_count,
                hidden_size=config.hidden_size,
                params_dtype=torch.bfloat16,
                hc_lowrank=config.hc_lowrank,
                rms_norm_eps=config.rms_norm_eps,
                hc_per_branch_norm=True,
            )
            self.hyper_connection_mixer = GatedResidual(
                hc_config,
                use_combine=False,
                prefix=maybe_prefix(prefix, "hyper_connection_mixer"),
            )
        else:
            self.hyper_connection_mixer = None

        spec_config = vllm_config.speculative_config
        # MTP HC multi-stream outputs: when speculative method=="mtp" and the
        # model uses HC with hc_count>1, retain the pre-final-mixer multi-stream
        # hidden state [T, hc_count*H] so the MTP drafter can feed a real
        # multi-stream backbone hidden on its first step (scheme A). Derived
        # purely from config (NOT node identity) so P/D nodes stay consistent.
        needs_mtp_hidden = (
            spec_config is not None
            and getattr(spec_config, "method", None) == "mtp"
            and get_pp_group().is_last_rank
        )
        if needs_mtp_hidden:
            self._mtp_hidden_buffer = torch.empty(
                vllm_config.scheduler_config.max_num_batched_tokens,
                config.hc_count * config.hidden_size,
                dtype=vllm_config.model_config.dtype,
            )
        else:
            self._mtp_hidden_buffer = None

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        query_start_loc: torch.Tensor | None = None,
        ngram_context: torch.Tensor | None = None,
        deepstack_input_embeds: IntermediateTensors | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        if get_pp_group().is_first_rank:
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            else:
                if input_ids is None:
                    raise ValueError("input_ids or inputs_embeds is required")
                hidden_states = self.embed_input_ids(input_ids)
            hidden_states = hidden_states.repeat(1, self.config.hc_count)
        else:
            if intermediate_tensors is None:
                raise ValueError("pipeline stage requires intermediate tensors")
            hidden_states = intermediate_tensors["hidden_states"]

        block_output = None
        injection = None
        last_layer = None
        global _PASS_INDEX
        _PASS_INDEX += 1
        _trace = os.environ.get("QWEN38_NPU_TRACE") == "1"
        if _trace:
            print(
                f"TRACE embed: mean={hidden_states.mean().item():.4f} "
                f"std={hidden_states.std().item():.4f} "
                f"absmax={hidden_states.abs().max().item():.4f}",
                flush=True,
            )
        _dump_dir = os.environ.get("QWEN38_NPU_DUMP")
        if _dump_dir:
            os.makedirs(_dump_dir, exist_ok=True)
            torch.save(
                hidden_states.detach().to("cpu", torch.bfloat16),
                _dump_path(_dump_dir, "ours-embedding"),
            )
        for layer_idx, layer in islice(
            enumerate(self.layers), self.start_layer, self.end_layer
        ):
            last_layer = layer
            hidden_states, block_output, injection = layer(
                hidden_states=hidden_states,
                prev_block_output=block_output,
                prev_injection=injection,
                positions=positions,
                input_ids=input_ids,
                query_start_loc=query_start_loc,
                ngram_context=ngram_context,
            )
            if _trace and (
                os.environ.get("QWEN38_NPU_TRACE_ALL") == "1"
                or layer_idx in (0, 1, 2, 11, 23, 47)
            ):
                print(
                    f"TRACE layer{layer_idx}: layer_type={layer.layer_type} "
                    f"mean={hidden_states.mean().item():.4f} "
                    f"std={hidden_states.std().item():.4f} "
                    f"absmax={hidden_states.abs().max().item():.4f} "
                    f"block={'none' if block_output is None else 'set'}",
                    flush=True,
                )
            dump_dir = os.environ.get("QWEN38_NPU_DUMP")
            dump_layers = os.environ.get("QWEN38_NPU_DUMP_LAYERS")
            if dump_layers:
                wanted = {int(v) for v in dump_layers.split(",") if v.strip()}
            else:
                wanted = {0, 1, 2, 3, 11, 23, 47}
            if dump_dir and layer_idx in wanted:
                # The runtime delays each block's combine to the next boundary;
                # fold this layer's pending output so the tensor matches the
                # reference's per-layer `hidden-N` semantics.
                if block_output is None:
                    probe = hidden_states
                else:
                    from .ops.hc import hc_combine

                    probe = hc_combine(
                        hidden_states,
                        block_output,
                        injection,
                        self.config.hc_count,
                    )
                os.makedirs(dump_dir, exist_ok=True)
                torch.save(
                    probe.detach().to("cpu", torch.bfloat16),
                    _dump_path(dump_dir, f"ours-256-{layer_idx}"),
                )
            if deepstack_input_embeds is not None and layer_idx < len(
                deepstack_input_embeds
            ):
                deepstack_embed = deepstack_input_embeds[
                    f"deepstack_input_embeds_{layer_idx}"
                ]
                deepstack_embed = (
                    deepstack_embed.unsqueeze(-2)
                    .expand(
                        *deepstack_embed.shape[:-1],
                        self.config.hc_count,
                        self.config.hidden_size,
                    )
                    .flatten(-2)
                )
                # Deepstack is an external addition to the materialized
                # multi-stream state and therefore terminates delayed combine.
                hidden_states = layer.mlp_hyper_connection.combine(
                    hidden_states, block_output, injection
                )
                block_output = None
                injection = None
                hidden_states = hidden_states + deepstack_embed

        if not get_pp_group().is_last_rank:
            # PP transports one tensor, not the delayed HC tuple. Materialize
            # with the HC module that produced the pending injection.
            if last_layer is not None and block_output is not None:
                hidden_states = last_layer.mlp_hyper_connection.combine(
                    hidden_states, block_output, injection
                )
            return IntermediateTensors({"hidden_states": hidden_states})

        # The final mixer consumes the last pending combine and returns both
        # the sampled single stream and the materialized multi-stream state.
        final_mixer = self.hyper_connection_mixer
        assert final_mixer is not None
        multi_hidden, sample_hidden_states, _ = final_mixer.combine_and_mix(
            hidden_states, block_output, injection
        )
        if self._mtp_hidden_buffer is not None:
            # Capture the pre-final-mixer multi-stream hidden state
            # [T, hc_count*H] for the MTP drafter (zero extra compute:
            # this tensor is needed by the final mixer regardless).
            num_tokens = multi_hidden.shape[0]
            self._mtp_hidden_buffer[:num_tokens].copy_(multi_hidden)
        return sample_hidden_states

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        weights = (
            (
                _remap_qsa_cache_scale_name(name, self._qsa_layer_ids),
                weight,
            )
            for name, weight in weights
        )
        weights = _fuse_packed_splits(weights)
        weights = maybe_fuse_shared_experts(
            weights,
            n_routed_experts=getattr(self.config, "num_experts", 0) or 0,
            n_shared_experts=1,
            ckpt_prefix="mlp.shared_expert",
        )
        weights = _merge_hc_stacked(weights)
        # Non-persistent PLE state rebuilt in __init__; skip any ckpt
        # column for them.
        skip_substrs = [
            "hashstats_",
            "token_lookup",
            "hyper_connection_mixer.block_inject_weight",
        ]
        loader = AutoWeightsLoader(
            self,
            skip_substrs=skip_substrs,
            ignore_unexpected_suffixes=_QWEN38_FLASH_NEXT_IGNORED_MISSING_SUFFIXES.copy(),
        )
        loaded = loader.load_weights(
            weights,
            mapper=self.hf_to_vllm_mapper,
        )
        return loaded


class Qwen3_8FlashNextForCausalLM(
    nn.Module,
    HasInnerState,
    SupportsLoRA,
    SupportsMRoPE,
    SupportsPP,
    Qwen3_8FlashNextMixtureOfExperts,
    IsHybrid,
):
    packed_modules_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
        "in_proj_qkvz": ["in_proj_qkv", "in_proj_z"],
        "in_proj_ba": ["in_proj_b", "in_proj_a"],
        "input_mix_weight_down_block_inject": [
            "input_mix_weight_down",
            "block_inject_weight",
            "_input_mix_padding",
        ],
    }
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={"model.language_model.": "model."}
    )
    requires_raw_input_tokens = True

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config: Qwen3_8FlashNextTextConfig = vllm_config.model_config.hf_text_config
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config
        self.quant_config = vllm_config.quant_config
        self.config = config
        self.scheduler_config = vllm_config.scheduler_config
        if vllm_config.cache_config.mamba_cache_mode == "all":
            raise NotImplementedError(
                "Qwen3.8-Flash-Next currently does not support 'all' prefix caching, "
                "please use '--mamba-cache-mode=align' instead"
            )
        self.model = Qwen3_8FlashNextModel(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        self.logits_processor = LogitsProcessor(config.vocab_size)
        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )
        self.set_moe_parameters(self.model.layers)
        self._set_expert_mapping()
        enable_qwen38next_low_latency_gemm(self, self.model_config.dtype)

    def _set_expert_mapping(self) -> None:
        """Let the fused experts load the checkpoint's fused 3-D expert tensors.

        `FusedMoE.load_weights` refuses to run without `expert_mapping`, and its
        generic builder only covers per-expert `gate_proj`/`up_proj` files. This
        checkpoint stores `experts.gate_up_proj` / `experts.down_proj` fused
        over experts, which the `w1`/`w3` shard ids deconcatenate. For 3-D fused
        tensors that same field is reused as the *chunk index*: `w1` must be 0
        and `w3` must be 1, or the gate half is stored twice and `up` never
        loads.
        """
        mapping = [
            ("experts.w13_weight", "experts.gate_up_proj", 0, "w1"),
            ("experts.w13_weight", "experts.gate_up_proj", 1, "w3"),
            ("experts.w2_weight", "experts.down_proj", 0, "w2"),
        ]
        for layer in self.model.layers:
            experts = getattr(getattr(layer, "mlp", None), "experts", None)
            if experts is not None:
                experts.expert_mapping = list(mapping)

    @staticmethod
    def get_model_state_cls():
        from .model_state import Qwen3_8FlashNextModelState

        return Qwen3_8FlashNextModelState

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor | IntermediateTensors:
        # Forward kwargs unchanged so the runner's _maybe_add_ngram_kwargs
        # path (query_start_loc / ngram_context) reaches Qwen3_8FlashNextModel.
        return self.model(
            input_ids,
            positions,
            intermediate_tensors,
            inputs_embeds,
            **kwargs,
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    @classmethod
    def get_ple_mamba_state_dtype_from_config(
        cls,
        vllm_config: VllmConfig,
    ) -> tuple[torch.dtype, ...]:
        return MambaStateDtypeCalculator.short_conv_state_dtype(
            vllm_config.model_config.dtype,
            vllm_config.cache_config.mamba_cache_dtype,
        )

    @classmethod
    def get_ple_mamba_state_shape_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[tuple[int, int]]:
        hf_config = vllm_config.model_config.hf_text_config
        conv_kernel_size = hf_config.ple_conv_kernel_size
        short_conv_dilation = hf_config.ngram_size
        conv_state_len = (conv_kernel_size - 1) * short_conv_dilation
        num_spec = (
            vllm_config.speculative_config.num_speculative_tokens
            if vllm_config.speculative_config
            else 0
        )
        hc_count = hf_config.hc_count
        hc_hidden_size = hf_config.hidden_size * hc_count
        return MambaStateShapeCalculator.short_conv_state_shape(
            tp_world_size=1,
            intermediate_size=hc_hidden_size,
            conv_kernel=conv_state_len + 1,
            num_spec=num_spec,
        )

    @classmethod
    def get_gdn_mamba_state_dtype_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[torch.dtype, torch.dtype]:
        return MambaStateDtypeCalculator.gated_delta_net_state_dtype(
            vllm_config.model_config.dtype,
            vllm_config.cache_config.mamba_cache_dtype,
            vllm_config.cache_config.mamba_ssm_cache_dtype,
        )

    @classmethod
    def get_gdn_mamba_state_shape_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[tuple[int, int], tuple[int, int]]:
        parallel_config = vllm_config.parallel_config
        hf_config = vllm_config.model_config.hf_text_config
        tp_size = parallel_config.tensor_parallel_size
        num_spec = (
            vllm_config.speculative_config.num_speculative_tokens
            if vllm_config.speculative_config
            else 0
        )
        return MambaStateShapeCalculator.gated_delta_net_state_shape(
            tp_size,
            hf_config.linear_num_key_heads,
            hf_config.linear_num_value_heads,
            hf_config.linear_key_head_dim,
            hf_config.linear_value_head_dim,
            hf_config.linear_conv_kernel_dim,
            num_spec,
        )

    @classmethod
    def get_mamba_state_dtype_from_config(
        cls,
        vllm_config: VllmConfig,
    ) -> tuple[torch.dtype, torch.dtype]:
        return cls.get_gdn_mamba_state_dtype_from_config(vllm_config)

    @classmethod
    def get_mamba_state_shape_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[tuple[int, int], tuple[int, int]]:
        return cls.get_gdn_mamba_state_shape_from_config(vllm_config)

    @classmethod
    def get_mamba_state_copy_func(
        cls,
    ) -> tuple[MambaStateCopyFunc, MambaStateCopyFunc]:
        return MambaStateCopyFuncCalculator.gated_delta_net_state_copy_func()

    @classmethod
    def get_mamba_state_copy_funcs(
        cls,
        mamba_types: set[MambaAttentionBackendEnum],
    ) -> MambaStateCopyFuncsByType:
        copy_funcs_by_type = {
            MambaAttentionBackendEnum.GDN_ATTN: cls.get_mamba_state_copy_func(),
            MambaAttentionBackendEnum.SHORT_CONV: (
                MambaStateCopyFuncCalculator.short_conv_state_copy_func()
            ),
        }
        missing_types = mamba_types - copy_funcs_by_type.keys()
        assert not missing_types, f"missing state copy funcs for {missing_types}"
        return {
            mamba_type: copy_funcs_by_type[mamba_type] for mamba_type in mamba_types
        }

    @classmethod
    def get_mamba_specs_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[MambaSpec, ...]:
        """Return all MambaSpecs for this model (GDN layers + PLE layer).

        The PLE layer uses a separate short_conv MambaSpec whose page_size_bytes
        may exceed the GDN spec; callers should take the maximum.
        """
        return (
            MambaSpec(
                shapes=cls.get_gdn_mamba_state_shape_from_config(vllm_config),
                dtypes=cls.get_gdn_mamba_state_dtype_from_config(vllm_config),
                block_size=-1,
            ),
            MambaSpec(
                shapes=cls.get_ple_mamba_state_shape_from_config(vllm_config),
                dtypes=cls.get_ple_mamba_state_dtype_from_config(vllm_config),
                block_size=-1,
                tp_replicated=True,
            ),
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        if os.environ.get("QWEN38_NPU_TRACE") == "1":
            print(
                f"TRACE pre-logits: mean={hidden_states.mean().item():.4f} "
                f"std={hidden_states.std().item():.4f} "
                f"absmax={hidden_states.abs().max().item():.4f}",
                flush=True,
            )
        return self.logits_processor(self.lm_head, hidden_states)

    def get_mtp_target_hidden_states(self) -> torch.Tensor | None:
        return self.model._mtp_hidden_buffer

    def get_mrope_input_positions(
        self,
        input_tokens: list[int],
        mm_features: list[MultiModalFeatureSpec],
    ) -> tuple[torch.Tensor, int]:
        positions = torch.arange(len(input_tokens), dtype=torch.long)
        return positions.unsqueeze(0).expand(3, -1), 0

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(
            self,
            skip_substrs=["mtp."],
            ignore_unexpected_suffixes=_QWEN38_FLASH_NEXT_IGNORED_MISSING_SUFFIXES.copy(),
        )
        return loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)


class Qwen3_8FlashNextProcessingInfo(Qwen3VLProcessingInfo):
    def get_hf_config(self) -> Qwen3_8FlashNextConfig:
        return self.ctx.get_hf_config(Qwen3_8FlashNextConfig)


@MULTIMODAL_REGISTRY.register_processor(
    Qwen3VLMultiModalProcessor,
    info=Qwen3_8FlashNextProcessingInfo,
    dummy_inputs=Qwen3VLDummyInputsBuilder,
)
class Qwen3_8FlashNextForConditionalGeneration(
    Qwen3_5ForConditionalGeneration,
    HasInnerState,
    Qwen3_8FlashNextMixtureOfExperts,
):
    """Qwen3-VL vision tower backed by the Qwen3.8-Flash-Next language model."""

    requires_raw_input_tokens = True

    packed_modules_mapping = Qwen3_5ForConditionalGeneration.packed_modules_mapping | {
        "input_mix_weight_down_block_inject": [
            "input_mix_weight_down",
            "block_inject_weight",
            "_input_mix_padding",
        ]
    }

    @staticmethod
    def get_model_state_cls():
        from .model_state import Qwen3_8FlashNextModelState

        return Qwen3_8FlashNextModelState

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model") -> None:
        nn.Module.__init__(self)
        config: Qwen3_8FlashNextConfig = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        multimodal_config = vllm_config.model_config.multimodal_config
        if multimodal_config is None:
            raise ValueError(
                "Qwen3_8FlashNextForConditionalGeneration requires multimodal_config"
            )

        self.config = config
        self.model_config = vllm_config.model_config
        self.multimodal_config = multimodal_config
        self.language_model_only = multimodal_config.language_model_only
        if self.language_model_only:
            self.use_data_parallel = False
            self.is_multimodal_pruning_enabled = False
            self.video_pruning_method = None
            self.video_pruning_rate = 0.0
            self._tokenizer = None
            self.visual = StageMissingLayer("vision_tower")
            self._tower_model_names = []
        else:
            self.use_data_parallel = multimodal_config.mm_encoder_tp_mode == "data"
            # `_init_video_pruning` ships in newer vLLM; on vllm-ascend 0.23 the
            # pruning knobs do not exist, so keep the flags at their text-only
            # defaults instead of failing the build.
            if hasattr(self, "_init_video_pruning"):
                self._init_video_pruning(multimodal_config)
            else:
                self.is_multimodal_pruning_enabled = False
                self.video_pruning_method = None
                self.video_pruning_rate = 0.0
            self._tokenizer = cached_tokenizer_from_config(vllm_config.model_config)

            with self._mark_tower_model(vllm_config, {"image", "video"}):
                self.visual = Qwen3_VisionTransformer(
                    config.vision_config,
                    norm_eps=config.text_config.rms_norm_eps,
                    quant_config=quant_config,
                    prefix=maybe_prefix(prefix, "visual"),
                )

        self.use_deepstack = (
            not self.language_model_only
            and bool(config.vision_config.deepstack_visual_indexes)
            and not isinstance(self.visual, StageMissingLayer)
        )
        self.deepstack_num_level = (
            len(config.vision_config.deepstack_visual_indexes)
            if self.use_deepstack
            else 0
        )
        self.visual_dim = config.vision_config.out_hidden_size
        self.multiscale_dim = self.visual_dim * self.deepstack_num_level

        if self.use_deepstack:
            self.deepstack_input_embeds = [
                torch.zeros(
                    vllm_config.scheduler_config.max_num_batched_tokens,
                    config.text_config.hidden_size,
                )
                for _ in range(self.deepstack_num_level)
            ]
            self.deepstack_input_embeds_num_tokens = 0

        with self._mark_language_model(vllm_config):
            self.language_model = Qwen3_8FlashNextForCausalLM(
                vllm_config=vllm_config,
                prefix=maybe_prefix(prefix, "language_model"),
            )

        self.make_empty_intermediate_tensors = (
            self.language_model.make_empty_intermediate_tensors
        )
        if not get_pp_group().is_first_rank and self.use_deepstack:
            assert self.language_model.model.start_layer >= len(
                config.vision_config.deepstack_visual_indexes
            ), (
                "start_layer should be greater than or equal to "
                "len(deepstack_visual_indexes)"
            )
        self.set_moe_parameters(self.language_model.model.layers)

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings: MultiModalEmbeddings | None = None,
        *,
        is_multimodal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        inputs_embeds = self._embed_text_input_ids(
            input_ids,
            self.language_model.embed_input_ids,
            is_multimodal=is_multimodal,
        )
        if multimodal_embeddings is None or len(multimodal_embeddings) == 0:
            return inputs_embeds
        if self.language_model_only:
            raise ValueError(
                "Qwen3.8-Flash-Next language_model_only does not accept "
                "multimodal embeddings"
            )

        is_multimodal = _require_is_multimodal(is_multimodal)
        if self.use_deepstack:
            deepstack_input_embeds, multimodal_embeddings = (
                self._compute_deepstack_embeds(
                    inputs_embeds=inputs_embeds,
                    multimodal_embeddings=multimodal_embeddings,
                    is_multimodal=is_multimodal,
                )
            )
        else:
            deepstack_input_embeds = None

        inputs_embeds = _merge_multimodal_embeddings(
            inputs_embeds=inputs_embeds,
            multimodal_embeddings=multimodal_embeddings,
            is_multimodal=is_multimodal,
        )
        if deepstack_input_embeds is not None:
            self._set_deepstack_input_embeds(deepstack_input_embeds)
        return inputs_embeds

    def get_mtp_target_hidden_states(self) -> torch.Tensor | None:
        return self.language_model.get_mtp_target_hidden_states()

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor | IntermediateTensors:
        if intermediate_tensors is not None:
            inputs_embeds = None
        if inputs_embeds is not None and get_pp_group().is_first_rank:
            deepstack_input_embeds = self._get_deepstack_input_embeds(
                inputs_embeds.size(0)
            )
        else:
            deepstack_input_embeds = None

        hidden_states = self.language_model.model(
            input_ids=input_ids,
            positions=positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
            query_start_loc=kwargs.get("query_start_loc"),
            ngram_context=kwargs.get("ngram_context"),
            deepstack_input_embeds=deepstack_input_embeds,
        )
        if inputs_embeds is not None and get_pp_group().is_first_rank:
            self._clear_deepstack_input_embeds(inputs_embeds.size(0))
        return hidden_states

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(
            self,
            skip_prefixes=["visual."] if self.language_model_only else None,
            skip_substrs=["mtp."],
            ignore_unexpected_suffixes=_QWEN38_FLASH_NEXT_IGNORED_MISSING_SUFFIXES.copy(),
        )
        loaded = loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)
        if os.environ.get("QWEN38_NPU_TRACE") == "1":
            probes = {
                "embed": self.language_model.model.embed_tokens.weight,
                "lm_head": self.language_model.lm_head.weight,
                "l0_qkvz": self.language_model.model.layers[0].linear_attn.in_proj_qkvz.weight,
                "l0_hc_down": self.language_model.model.layers[
                    0
                ].attn_hyper_connection.input_mix_weight_down_block_inject.weight,
                "l0_w13": self.language_model.model.layers[0].mlp.experts.w13_weight,
                "l0_router": self.language_model.model.layers[0].mlp.gate.weight,
            }
            for name, param in probes.items():
                with torch.no_grad():
                    print(
                        f"TRACE weights {name}: std={param.std().item():.5f} "
                        f"absmax={param.abs().max().item():.5f} "
                        f"zeros={int((param == 0).all().item())}",
                        flush=True,
                    )
        if os.environ.get("QWEN38_NPU_VERIFY_WEIGHTS") == "1":
            self._verify_checkpoint_slices()
        return loaded

    def _verify_checkpoint_slices(self) -> None:
        """Compare a few loaded shards against the checkpoint rows verbatim."""
        import json

        from safetensors import safe_open
        from vllm.distributed import (
            get_tensor_model_parallel_rank,
            get_tensor_model_parallel_world_size,
        )

        model_dir = self.model_config.model
        with open(os.path.join(model_dir, "model.safetensors.index.json"), "rb") as fh:
            weight_map = json.load(fh)["weight_map"]

        def load(name: str) -> torch.Tensor:
            path = os.path.join(model_dir, weight_map[name])
            with safe_open(path, framework="pt", device="cpu") as src:
                return src.get_tensor(name).to(torch.bfloat16)

        rank = get_tensor_model_parallel_rank()
        world = get_tensor_model_parallel_world_size()

        def tp_slice(tensor: torch.Tensor, sizes: list[int]) -> torch.Tensor:
            parts, offset = [], 0
            for size in sizes:
                shard = tensor[offset : offset + size]
                offset += size
                parts.append(shard[rank * (size // world) : (rank + 1) * (size // world)])
            return torch.cat(parts, 0)

        gdn = self.language_model.model.layers[0].linear_attn
        expected = torch.cat(
            [
                load("model.language_model.layers.0.linear_attn.in_proj_qkv.weight"),
                load("model.language_model.layers.0.linear_attn.in_proj_z.weight"),
            ],
            0,
        )
        expected = tp_slice(expected, list(gdn.in_proj_qkvz.output_sizes))
        expected = expected.to(gdn.in_proj_qkvz.weight.device)
        diff = (gdn.in_proj_qkvz.weight.detach().float() - expected.float()).abs()
        print(
            f"VERIFY in_proj_qkvz: shape={tuple(gdn.in_proj_qkvz.weight.shape)} "
            f"maxdiff={diff.max().item():.5f} mean={diff.mean().item():.6f}",
            flush=True,
        )

        embed = self.language_model.model.embed_tokens
        start = embed.shard_indices.org_vocab_start_index
        end = embed.shard_indices.org_vocab_end_index
        ckpt_embed = load("model.language_model.embed_tokens.weight")[start:end]
        ckpt_embed = ckpt_embed.to(embed.weight.device)
        committed = embed.weight.detach()[: ckpt_embed.shape[0]].float()
        diff = (committed - ckpt_embed.float()).abs()
        print(
            f"VERIFY embed: rows={ckpt_embed.shape[0]} "
            f"maxdiff={diff.max().item():.5f} mean={diff.mean().item():.6f}",
            flush=True,
        )

    @classmethod
    def get_mamba_state_dtype_from_config(
        cls,
        vllm_config: VllmConfig,
    ) -> tuple[torch.dtype, torch.dtype]:
        return Qwen3_8FlashNextForCausalLM.get_mamba_state_dtype_from_config(
            vllm_config
        )

    @classmethod
    def get_mamba_state_shape_from_config(
        cls,
        vllm_config: VllmConfig,
    ) -> tuple[tuple[int, int], tuple[int, int]]:
        return Qwen3_8FlashNextForCausalLM.get_mamba_state_shape_from_config(
            vllm_config
        )

    @classmethod
    def get_mamba_state_copy_func(
        cls,
    ) -> tuple[MambaStateCopyFunc, MambaStateCopyFunc]:
        return Qwen3_8FlashNextForCausalLM.get_mamba_state_copy_func()

    @classmethod
    def get_mamba_state_copy_funcs(
        cls,
        mamba_types: set[MambaAttentionBackendEnum],
    ) -> MambaStateCopyFuncsByType:
        return Qwen3_8FlashNextForCausalLM.get_mamba_state_copy_funcs(mamba_types)

    @classmethod
    def get_mamba_specs_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[MambaSpec, ...]:
        return Qwen3_8FlashNextForCausalLM.get_mamba_specs_from_config(vllm_config)


__all__ = [
    "Qwen3_8FlashNextDecoderLayer",
    "Qwen3_8FlashNextForCausalLM",
    "Qwen3_8FlashNextForConditionalGeneration",
    "Qwen3_8FlashNextMixtureOfExperts",
    "Qwen3_8FlashNextModel",
    "Qwen3_8FlashNextSparseMoeBlock",
]
