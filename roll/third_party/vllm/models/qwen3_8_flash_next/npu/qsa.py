# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""QSA owner for Ascend NPU — torch sparse-paged attention instead of FA/Triton."""

from __future__ import annotations

import logging
import os
import re
from typing import ClassVar, cast

import torch
from torch import nn

from vllm.config import VllmConfig
from vllm.config.cache import CacheDType
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.attention.attention import (
    set_default_quant_scales,
)
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.model_executor.layers.linear import QKVParallelLinear, RowParallelLinear
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding import MRotaryEmbedding, get_rope
from vllm.model_executor.models.qwen3_next import Qwen3NextAttention
from vllm.platforms import current_platform
from vllm.transformers_utils.configs.qwen3_8_flash_next import (
    Qwen3_8FlashNextTextConfig,
)
from vllm.utils.torch_utils import (
    LayerNameType,
    _encode_layer_name,
    _resolve_layer_name,
    canonicalize_singleton_dim_strides,
    direct_register_custom_op,
    kv_cache_dtype_str_to_dtype,
)
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionType,
)
from vllm.v1.attention.backends.fa_utils import is_flash_attn_varlen_func_available
from vllm.v1.attention.backends.flash_attn import (
    FlashAttentionBackend,
    FlashAttentionImpl,
    FlashAttentionMetadata,
    FlashAttentionMetadataBuilder,
)

from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheSpec,
    get_kv_quant_mode,
)

from ..common.qsa_cache import QSAForwardMetadata
from . import model
from .indexer_qsa import QSAIndexer

logger = logging.getLogger(__name__)


class Qwen3_8FlashNextQSAMetadataBuilder(FlashAttentionMetadataBuilder):
    """Flash metadata supporting uniform decode and target-verify graphs."""

    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.UNIFORM_BATCH


class Qwen3_8FlashNextQSAFlashAttentionBackend(FlashAttentionBackend):
    """FullAttentionSpec backend used by the merged QSA owner."""

    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.bfloat16]
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = ["auto", "bfloat16"]

    @staticmethod
    def get_name() -> str:
        return "QWEN38_FLASH_NEXT_QSA_TRITON"

    @staticmethod
    def get_impl_cls() -> type[Qwen3_8FlashNextQSAFlashAttentionImpl]:
        return Qwen3_8FlashNextQSAFlashAttentionImpl

    @staticmethod
    def get_builder_cls() -> type[Qwen3_8FlashNextQSAMetadataBuilder]:
        return Qwen3_8FlashNextQSAMetadataBuilder

    @classmethod
    def is_sparse(cls) -> bool:
        return True

    @classmethod
    def supports_kv_connector(cls) -> bool:
        return False


class Qwen3_8FlashNextQSAFlashAttentionImpl(FlashAttentionImpl):
    """Run paged sparse GQA with the QSA Triton kernel."""

    supports_dcp: bool = False
    supports_pcp: bool = False

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # The CUDA build refuses to start without FlashAttention. On NPU the
        # actual forward path is `qsa_sparse_paged_attention` (plain torch), so
        # FlashAttention availability only decides whether the CUDA kernel could
        # be used — same fallback shape as the training side's eager QSA.
        if not is_flash_attn_varlen_func_available():
            logger.warning(
                "FlashAttention is unavailable on this device; Qwen3.8-Flash-Next "
                "QSA will use its torch sparse-paged implementation."
            )
        if self.dcp_world_size != 1:
            raise NotImplementedError(
                "Qwen3.8-Flash-Next QSA does not support decode context parallelism"
            )
        if self.kv_cache_dtype not in ("auto", "bfloat16"):
            raise NotImplementedError(
                "Qwen3.8-Flash-Next QSA requires a BF16 main KV cache"
            )
        self.supports_quant_query_input = False

    def forward_qsa(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: FlashAttentionMetadata,
        output: torch.Tensor,
        token_to_req: torch.Tensor,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del key, value
        if output_scale is not None or output_block_scale is not None:
            raise NotImplementedError("QSA does not support fused output quantization")
        if self.alibi_slopes is not None or self.sinks is not None:
            raise NotImplementedError("QSA does not support ALiBi or attention sinks")
        if self.sliding_window != (-1, -1):
            raise NotImplementedError("QSA does not support sliding-window attention")

        num_tokens = attn_metadata.num_actual_tokens
        output.zero_()
        if num_tokens == 0:
            return output

        topk_buffer = getattr(layer, "topk_indices_buffer", None)
        if topk_buffer is None:
            raise RuntimeError("QSA owner did not provide its top-k buffer")
        logical_indices = topk_buffer[:num_tokens]
        token_to_req = token_to_req[:num_tokens]
        key_cache, value_cache = kv_cache.transpose(1, 2).split(self.head_size, dim=-1)
        key_cache = canonicalize_singleton_dim_strides(key_cache)
        value_cache = canonicalize_singleton_dim_strides(value_cache)
        if key_cache.dtype != torch.bfloat16 or query.dtype != torch.bfloat16:
            raise NotImplementedError("Qwen3.8-Flash-Next QSA requires BF16 Q/K/V")

        from .ops.qsa import qsa_sparse_paged_attention

        qsa_sparse_paged_attention(
            query[:num_tokens],
            key_cache,
            value_cache,
            logical_indices,
            attn_metadata.block_table,
            token_to_req,
            output[:num_tokens],
        )
        return output


class Qwen3_8FlashNextQSAAttention(Qwen3NextAttention, AttentionLayerBase):
    """Merged Qwen full-attention owner with a QSA index side branch."""

    supports_dcp = False

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        config: Qwen3_8FlashNextTextConfig,
        layer_id: int,
        quant_config: QuantizationConfig | None = None,
        reduce_results: bool = True,
        prefix: str = "",
    ) -> None:
        nn.Module.__init__(self)
        cache_config = vllm_config.cache_config
        model_config = vllm_config.model_config
        if cache_config is None:
            raise ValueError("Qwen3.8-Flash-Next QSA requires a paged KV cache")
        if model_config.dtype != torch.bfloat16:
            raise NotImplementedError("Qwen3.8-Flash-Next QSA currently requires BF16")
        if cache_config.cache_dtype not in ("auto", "bfloat16"):
            raise NotImplementedError(
                "Qwen3.8-Flash-Next QSA requires a BF16 main KV cache"
            )
        if getattr(quant_config, "kv_cache_scheme", None) is not None:
            raise NotImplementedError(
                "Qwen3.8-Flash-Next QSA does not support KV quantization"
            )
        parallel_config = vllm_config.parallel_config
        if (
            parallel_config.prefill_context_parallel_size > 1
            or parallel_config.decode_context_parallel_size > 1
        ):
            raise NotImplementedError(
                "Qwen3.8-Flash-Next QSA does not support context parallelism"
            )
        if not getattr(config, "is_causal", True):
            raise NotImplementedError(
                "Qwen3.8-Flash-Next QSA requires causal decoder attention"
            )

        self.config = config
        self.hidden_size = int(config.hidden_size)
        tp_size = get_tensor_model_parallel_world_size()
        self.total_num_heads = int(config.num_attention_heads)
        if self.total_num_heads % tp_size:
            raise ValueError("QSA attention heads must be divisible by TP size")
        self.num_heads = self.total_num_heads // tp_size
        self.total_num_kv_heads = int(config.num_key_value_heads)
        if self.total_num_kv_heads >= tp_size:
            if self.total_num_kv_heads % tp_size:
                raise ValueError("QSA KV heads must be divisible by TP size")
        elif tp_size % self.total_num_kv_heads:
            raise ValueError("TP size must be divisible by replicated QSA KV heads")
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
        self.head_dim = int(config.head_dim or self.hidden_size // self.num_heads)
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5
        self.dual_chunk_attention_config = getattr(
            config, "dual_chunk_attention_config", None
        )
        if self.dual_chunk_attention_config is not None:
            raise NotImplementedError(
                "Qwen3.8-Flash-Next QSA does not support dual-chunk RoPE"
            )
        # Qwen3.8-Flash-Next full-attention checkpoints always pack a sigmoid output
        # gate next to Q, even when an inherited config default says otherwise.
        self.attn_output_gate = True

        self.qkv_proj = QKVParallelLinear(
            self.hidden_size,
            self.head_dim,
            self.total_num_heads * (1 + self.attn_output_gate),
            self.total_num_kv_heads,
            bias=False,
            quant_config=model.without_modelopt_fp4(quant_config),
            prefix=f"{prefix}.qkv_proj",
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            self.hidden_size,
            bias=False,
            reduce_results=reduce_results,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )
        self.rotary_emb = get_rope(
            head_size=self.head_dim,
            max_position=config.max_position_embeddings,
            rope_parameters=config.rope_parameters,
        )
        self.q_norm = GemmaRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = GemmaRMSNorm(self.head_dim, eps=config.rms_norm_eps)

        mm_config = model_config.multimodal_config
        text_only = mm_config is None or mm_config.language_model_only
        mrope_section = getattr(self.rotary_emb, "mrope_section", None)
        supports_mrope = bool(
            type(self.rotary_emb) is MRotaryEmbedding
            and mrope_section
            and len(mrope_section) == 3
            and sum(mrope_section) == self.rotary_emb.rotary_dim // 2
            and getattr(self.rotary_emb, "mrope_interleaved", False)
        )
        supports_dtype = getattr(self.rotary_emb, "dtype", None) in (
            torch.float16,
            torch.bfloat16,
        )
        self.use_fused_qk_norm_rope_gate = (
            self.attn_output_gate
            and getattr(self.rotary_emb, "is_neox_style", False)
            and current_platform.is_cuda()
            and supports_dtype
            and (text_only or supports_mrope)
        )

        self.layer_name = f"{prefix}.attn"
        self.attn_type = AttentionType.DECODER
        self.kv_cache_dtype = cache_config.cache_dtype
        self.kv_cache_torch_dtype = kv_cache_dtype_str_to_dtype(
            self.kv_cache_dtype, model_config
        )
        if self.kv_cache_torch_dtype != torch.bfloat16:
            raise NotImplementedError(
                "Qwen3.8-Flash-Next QSA requires BF16 cache storage"
            )
        self.kv_sharing_target_layer_name = None
        self.kv_cache = torch.tensor([])
        set_default_quant_scales(self, register_buffer=True)

        try:  # NPU rides on the Ascend backend for metadata and KV plumbing
            from vllm_ascend.attention.attention_v1 import AscendAttentionBackend

            self.attn_backend = AscendAttentionBackend
        except ImportError:  # pragma: no cover - non-Ascend builds
            self.attn_backend = Qwen3_8FlashNextQSAFlashAttentionBackend
        self.impl = Qwen3_8FlashNextQSAFlashAttentionImpl(
            self.num_heads,
            self.head_dim,
            self.scaling,
            self.num_kv_heads,
            None,
            None,
            self.kv_cache_dtype,
            None,
            AttentionType.DECODER,
            None,
        )
        self.indexer = QSAIndexer(
            vllm_config=vllm_config,
            config=config,
            layer_id=layer_id,
            rotary_emb=self.rotary_emb,
            quant_config=quant_config,
            prefix=f"{prefix}.indexer",
        )
        max_tokens = vllm_config.scheduler_config.max_num_batched_tokens
        self.register_buffer(
            "topk_indices_buffer",
            torch.empty(
                max_tokens,
                self.indexer.output_width,
                dtype=torch.int32,
            ),
            persistent=False,
        )

        static_context = vllm_config.compilation_config.static_forward_context
        if self.layer_name in static_context:
            raise ValueError(f"Duplicate layer name: {self.layer_name}")
        static_context[self.layer_name] = self
        # The ascend runner class is imported after `install()` ran, so its
        # KV-cache spec hook is installed here, once the model is being built.
        try:
            from roll.third_party.vllm import qwen38_npu

            qwen38_npu.patch_loaded_runners()
        except Exception:  # noqa: BLE001 - registration is best effort
            pass

    def get_attn_backend(self) -> type[AttentionBackend]:
        # vllm-ascend only builds metadata for its own backends, so the QSA
        # layers reuse the Ascend full-attention backend for metadata and the
        # KV-cache plumbing; the sparse math happens in `_run_qsa`.
        try:
            from vllm_ascend.attention.attention_v1 import AscendAttentionBackend

            return AscendAttentionBackend
        except ImportError:  # pragma: no cover - non-Ascend builds
            return self.attn_backend

    def get_kv_cache_spec(self, vllm_config: VllmConfig) -> KVCacheSpec:
        spec = FullAttentionSpec(
            block_size=int(vllm_config.cache_config.block_size),
            num_kv_heads=self.num_kv_heads,
            head_size=self.head_dim,
            dtype=self.kv_cache_torch_dtype,
        )
        if os.environ.get("QWEN38_NPU_DEBUG") == "1":
            print(f"QSA-DEBUG spec name={self.layer_name} -> {type(spec).__name__}", flush=True)
        return spec

    def _run_qsa(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        """QSA attention on NPU: Ascend metadata + our torch sparse-paged kernel.

        vllm-ascend only builds metadata for its own attention backends, so this
        layer rides on `AscendMetadata` (slot mapping, block tables, query
        starts) and performs the sparse gather/softmax itself; the token
        selection still comes from the model's own indexer, as on CUDA.
        """
        from .ops.qsa import qsa_sparse_paged_attention

        metadata = get_forward_context().attn_metadata
        if isinstance(metadata, list):
            metadata = metadata[0]
        if os.environ.get("QWEN38_NPU_DEBUG") == "1":
            keys = (list(metadata.keys()) if isinstance(metadata, dict)
                    else type(metadata).__name__)
            ctx = get_forward_context()
            bases = isinstance(self, AttentionLayerBase)
            static = getattr(ctx, "static_forward_context", {}) or {}
            alb_names = [k for k, v in static.items() if isinstance(v, AttentionLayerBase)]
            print(f"QSA-DEBUG meta={keys} name={self.layer_name} alb={alb_names}",
                  flush=True)
        meta = _pick_metadata(metadata, self.layer_name)
        num_tokens = query.shape[0]
        if meta is None or os.environ.get("QWEN38_NPU_DENSE") == "1":
            # No metadata (warmup/profile) or an explicit dense request: attend
            # over this batch's own K/V instead of the paged sparse path.
            _dense_causal_attention(query, key, value, output)
            return
        kv_cache = self.kv_cache
        if os.environ.get("QWEN38_NPU_DEBUG") == "1" and not getattr(self, "_kv_logged", False):
            self._kv_logged = True
            shapes = (
                [tuple(t.shape) for t in kv_cache]
                if not torch.is_tensor(kv_cache)
                else f"tensor{tuple(kv_cache.shape)}"
            )
            logger.info("QSA %s kv_cache=%s slots=%s block_tables=%s", self.layer_name,
                        shapes, tuple(meta.slot_mapping.shape),
                        None if getattr(meta, "block_tables", None) is None
                        else tuple(meta.block_tables.shape))
            logger.info("QSA %s raw_key_cache bound=%s", self.layer_name,
                        getattr(self.indexer.raw_key_cache, "kv_cache", None) is not None)
        if torch.is_tensor(kv_cache) and kv_cache.numel() == 0:
            # No paged cache bound yet: attend over this batch's own K/V so the
            # engine can still run end to end while cache binding is sorted out.
            _dense_causal_attention(query, key, value, output)
            return
        k_cache, v_cache = kv_cache[0], kv_cache[1]
        if k_cache.numel() == 0:
            _dense_causal_attention(query, key, value, output)
            return
        slots = meta.slot_mapping.reshape(-1)[:num_tokens]
        tag = _qsa_layer_tag(self.layer_name)
        _qsa_dump(tag, "q", query)
        _qsa_dump(tag, "k", key)
        _qsa_dump(tag, "v", value)
        _qsa_dump(tag, "slots", slots)
        _write_cache_rows(k_cache, slots, key)
        _write_cache_rows(v_cache, slots, value)
        _debug_sync("main-kv-write")
        selected = self.indexer(
            hidden_states,
            positions,
            self.topk_indices_buffer[:num_tokens],
        )
        _qsa_dump(tag, "selected", selected)
        _debug_sync("indexer")
        block_table = getattr(meta, "block_tables", None)
        token_to_req = _token_to_request(meta, num_tokens)
        attention = qsa_sparse_paged_attention(
            query, k_cache, v_cache, selected.to(torch.int32), block_table, token_to_req
        )
        _qsa_dump(tag, "attn", attention)
        _debug_sync("sparse-attn")
        # The selected path returns [tokens, heads, head_dim]; the caller's
        # buffer is [tokens, heads * head_dim].
        output.copy_(attention.reshape(output.shape))
        _debug_sync("qsa-out")

    def _project_qkv_gate(
        self,
        qkv: torch.Tensor,
        positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Split the fused QKV(+gate) projection and normalise/rope Q and K.

        The CUDA build inherits this from the fork's `Qwen3NextAttention`;
        vllm-ascend 0.23 has no such method, so it is spelled out here with the
        same split order: the query half of the fused output carries queries and
        output gate interleaved per head.
        """
        tag = _qsa_layer_tag(self.layer_name)
        _qsa_dump(tag, "qkv", qkv)
        _qsa_dump(tag, "pos", positions)
        if self.attn_output_gate:
            q_gate, k, v = qkv.split([self.q_size * 2, self.kv_size, self.kv_size], dim=-1)
            orig_shape = q_gate.shape[:-1]
            q_gate = q_gate.view(*orig_shape, self.num_heads, -1)
            q, gate = torch.chunk(q_gate, 2, dim=-1)
            q = q.reshape(*orig_shape, -1)
            gate = gate.reshape(*orig_shape, -1)
        else:
            q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            gate = None
        _qsa_dump(tag, "q-pre-norm", q)
        q = self.q_norm(q.view(-1, self.num_heads, self.head_dim)).view(q.shape)
        _qsa_dump(tag, "q-post-norm", q)
        k = self.k_norm(k.view(-1, self.num_kv_heads, self.head_dim)).view(k.shape)
        _qsa_dump(tag, "k-post-norm", k)
        q, k = self.rotary_emb(positions, q, k)
        return q, k, v, gate

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v, gate = self._project_qkv_gate(qkv, positions)
        num_tokens = hidden_states.shape[0]
        query = q.view(num_tokens, self.num_heads, self.head_dim)
        key = k.view(num_tokens, self.num_kv_heads, self.head_dim)
        value = v.view(num_tokens, self.num_kv_heads, self.head_dim)
        _qsa_dump(_qsa_layer_tag(self.layer_name), "hidden", hidden_states)
        _qsa_dump(_qsa_layer_tag(self.layer_name), "q-rope", query)
        _qsa_dump(_qsa_layer_tag(self.layer_name), "k-rope", key)
        attn_output = torch.empty_like(query)
        self._run_qsa(hidden_states, positions, query, key, value, attn_output)
        flat_output = attn_output.view(num_tokens, -1)
        if gate is not None:
            flat_output = flat_output * torch.sigmoid(gate)
        output, _ = self.o_proj(flat_output)
        return output


def qwen3_8_flash_next_qsa_with_output(
    hidden_states: torch.Tensor,
    positions: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    output: torch.Tensor,
    layer_name: LayerNameType,
) -> None:
    """Run the complete QSA state/update/attend transaction."""

    layer_name = _resolve_layer_name(layer_name)
    layer = get_forward_context().no_compile_layers[layer_name]
    if not isinstance(layer, Qwen3_8FlashNextQSAAttention):
        raise TypeError(f"{layer_name} is not a Qwen3.8-Flash-Next QSA owner")
    layer._run_qsa(
        hidden_states,
        positions,
        query,
        key,
        value,
        output,
    )


def qwen3_8_flash_next_qsa_with_output_fake(
    hidden_states: torch.Tensor,
    positions: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    output: torch.Tensor,
    layer_name: LayerNameType,
) -> None:
    del hidden_states, positions, query, key, value, output, layer_name


direct_register_custom_op(
    op_name="qwen3_8_flash_next_qsa_with_output",
    op_func=qwen3_8_flash_next_qsa_with_output,
    mutates_args=["output"],
    fake_impl=qwen3_8_flash_next_qsa_with_output_fake,
)


def _debug_sync(label: str) -> None:
    """Surface an async device failure at the stage that produced it."""
    if os.environ.get("QWEN38_NPU_SYNC") == "1":
        torch.npu.synchronize()
        logger.info("qsa stage %s ok", label)


def _qsa_layer_tag(layer_name: str) -> str | None:
    """Layer index when QSA stage dumps are enabled for this layer."""
    wanted = (os.environ.get("QWEN38_NPU_DUMP_QSA") or "").strip()
    if not wanted:
        return None
    layers = {v.strip() for v in wanted.split(",") if v.strip()}
    match = re.search(r"layers\.(\d+)\.", layer_name or "")
    if match is None:
        return None
    index = match.group(1)
    return index if ("all" in layers or index in layers) else None


def _qsa_dump(tag: str, name: str, value: torch.Tensor) -> None:
    """Pass- and rank-tagged CPU copy of one QSA stage, for prefill-vs-decode parity.

    q/k/v are TP-sharded, so without the rank tag every rank overwrites the same
    file and two runs end up comparing different shards.
    """
    dump_dir = os.environ.get("QWEN38_NPU_DUMP")
    if not dump_dir or tag is None:
        return
    from vllm.distributed import get_tensor_model_parallel_rank

    from .model import _dump_path

    torch.save(
        value.detach().to("cpu"),
        _dump_path(dump_dir, f"qsa-L{tag}-{name}", get_tensor_model_parallel_rank()),
    )


def _dense_causal_attention(query: torch.Tensor, key: torch.Tensor,
                            value: torch.Tensor, output: torch.Tensor) -> None:
    """Attend over the current batch's own K/V when no paged cache is bound.

    Wiring fallback only: it ignores the indexer selection, so it must not be
    used once the paged QSA cache is available.
    """
    num_tokens = query.shape[0]
    num_heads = query.shape[1]
    num_kv = key.shape[1]
    group = num_heads // num_kv
    head_dim = query.shape[-1]
    q = query.float().transpose(0, 1)                       # [heads, T, d]
    k = key.float().repeat_interleave(group, dim=1).transpose(0, 1)
    v = value.float().repeat_interleave(group, dim=1).transpose(0, 1)
    scores = torch.matmul(q, k.transpose(1, 2)) * head_dim ** -0.5
    causal = torch.arange(num_tokens, device=query.device)
    allowed = causal[None, :] <= causal[:, None]
    scores = scores.masked_fill(~allowed[None], float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    attended = torch.matmul(probs, v)                       # [heads, T, d]
    output.copy_(attended.transpose(0, 1).to(output.dtype))


def _pick_metadata(metadata, layer_name: str):
    """Pick the Ascend full-attention metadata out of the per-backend dict.

    Returns None when only other backends (e.g. GDN) produced metadata; the
    caller then falls back to attending over the batch's own K/V.
    """
    if isinstance(metadata, dict):
        if layer_name in metadata:
            candidate = metadata[layer_name]
            return candidate if hasattr(candidate, "slot_mapping") else None
        for value in metadata.values():
            if hasattr(value, "slot_mapping"):
                return value
        return None
    return metadata if hasattr(metadata, "slot_mapping") else None


def _flat_paged_rows(cache: torch.Tensor):
    inner = tuple(int(s) for s in cache.shape[2:])
    inner_elems = 1
    for s in inner:
        inner_elems *= s
    if inner_elems <= 0 or cache.stride(1) % inner_elems or cache.stride(0) % inner_elems:
        raise ValueError("QSA paged cache inner rows must be contiguous")
    inner_strides = []
    acc = 1
    for s in reversed(inner):
        inner_strides.append(acc)
        acc *= s
    inner_strides = tuple(reversed(inner_strides))
    elem = cache.element_size()
    storage_elems = cache.untyped_storage().nbytes() // elem
    storage_offset = cache.storage_offset()
    avail_rows = (storage_elems - storage_offset) // inner_elems
    flat = torch.as_strided(
        cache, (avail_rows, *inner), (inner_elems, *inner_strides), storage_offset
    )
    return flat, cache.stride(0) // inner_elems, cache.stride(1) // inner_elems


def _write_cache_rows(cache: torch.Tensor, slots: torch.Tensor, rows: torch.Tensor) -> None:
    """Scatter token rows into a paged [blocks, block_size, heads, dim] cache."""
    if rows.shape[0] != slots.numel():
        return
    flat, page_stride, row_stride = _flat_paged_rows(cache)
    page_size = cache.shape[1]
    pages = cache.shape[0]
    slots = slots.to(torch.int64)
    page = torch.div(slots.clamp_min(0), page_size, rounding_mode="floor")
    offset = slots.clamp_min(0).remainder(page_size)
    valid = (slots >= 0) & (page < pages)
    index = page * page_stride + offset * row_stride
    safe_index = torch.where(valid, index, torch.zeros_like(index)).clamp(
        0, flat.shape[0] - 1
    )
    src = rows.reshape(rows.shape[0], *flat.shape[1:]).to(cache.dtype)
    mask = valid.reshape(valid.shape[0], *([1] * len(flat.shape[1:])))
    safe = torch.where(mask, src, flat[0].expand_as(src))
    flat.index_copy_(0, safe_index, safe)


def _token_to_request(meta, num_tokens: int) -> torch.Tensor:
    """Expand query-start offsets into a per-token request index."""
    starts = getattr(meta, "query_start_loc", None)
    device = getattr(meta.slot_mapping, "device", None) or torch.device("cpu")
    if starts is None or starts.numel() < 2:
        return torch.zeros(num_tokens, dtype=torch.int64, device=device)
    lengths = (starts[1:] - starts[:-1]).to(torch.int64)
    requests = torch.repeat_interleave(
        torch.arange(lengths.numel(), device=lengths.device), lengths
    )
    return requests[:num_tokens].to(torch.int64)


__all__ = [
    "QSAIndexer",
    "Qwen3_8FlashNextQSAAttention",
    "Qwen3_8FlashNextQSAFlashAttentionBackend",
    "Qwen3_8FlashNextQSAFlashAttentionImpl",
    "qwen3_8_flash_next_qsa_with_output",
]
