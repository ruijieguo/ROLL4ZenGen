# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen3.8-Flash-Next weight-free QSA indexer."""

from __future__ import annotations

import logging
import os
from typing import cast

import torch
from torch import nn

from vllm.config import VllmConfig
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.transformers_utils.configs.qwen3_8_flash_next import (
    Qwen3_8FlashNextTextConfig,
)

from ..common.qsa_cache import (
    QSACompressedKeyCache,
    QSAForwardMetadata,
    QSAKeyStateCache,
    canonical_qsa_rope_positions,
)
from .ops.qsa_pre_indexer import qsa_pre_indexer

logger = logging.getLogger(__name__)
_ROPE_LOGGED = False


def _debug_sync(label: str) -> None:
    """Surface an async device failure at the stage that produced it."""
    if os.environ.get("QWEN38_NPU_SYNC") == "1":
        torch.npu.synchronize()
        logger.info("qsa indexer stage %s ok", label)


def _gemma_rmsnorm(
    x: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
    """Gemma-style RMSNorm without flashinfer (CUDA-only on this build)."""
    dtype = x.dtype
    x32 = x.to(torch.float32)
    variance = x32.pow(2).mean(-1, keepdim=True)
    out = x32 * torch.rsqrt(variance + eps)
    return (out * (1.0 + weight.to(torch.float32))).to(dtype)


def _resolve_gemma_rmsnorm():
    try:
        from flashinfer.norm import gemma_rmsnorm
    except Exception:  # noqa: BLE001 - flashinfer ships no NPU build
        return _gemma_rmsnorm
    return gemma_rmsnorm


def apply_qsa_rope(
    rotary_emb: nn.Module,
    positions: torch.Tensor,
    tensor: torch.Tensor,
) -> torch.Tensor:
    """Apply the main attention's exact 1D/MRoPE composition to QSA heads.

    Torch implementation of what the CUDA build does with `triton_mrope` /
    `apply_rotary_emb.forward_cuda`: NeoX-style rotation over the first
    ``rotary_dim`` channels (pairing ``i`` with ``i + rotary_dim/4`` inside the
    first half), MRoPE axes selected per pair when positions are 2D.
    """

    num_tokens, _, head_dim = tensor.shape
    cache = rotary_emb._match_cos_sin_cache_dtype(tensor)  # noqa: SLF001
    cos_sin = cache[positions]
    cos, sin = cos_sin.chunk(2, dim=-1)
    if os.environ.get("QWEN38_NPU_DEBUG") == "1" and not _ROPE_LOGGED:
        globals()["_ROPE_LOGGED"] = True
        logger.info(
            "qsa rope: cache=%s cos_sin=%s positions=%s tensor=%s rotary_dim=%s",
            tuple(cache.shape), tuple(cos_sin.shape), tuple(positions.shape),
            tuple(tensor.shape), getattr(rotary_emb, "rotary_dim", None),
        )
    # Rotation width is bounded by the rope cache the tensor was matched against
    # and by this head's own size; the indexer head is narrower than the main
    # attention head, so `rotary_emb.rotary_dim` can overstate what is available
    # here.
    quarter = int(cos.shape[-1])
    half = min(2 * quarter, int(head_dim))
    quarter = half // 2

    if positions.ndim == 2:
        mrope_section = getattr(rotary_emb, "mrope_section", None)
        if not mrope_section:
            raise ValueError("MRoPE positions require mrope_section")
        pairs = torch.arange(quarter, device=tensor.device)
        section = tuple(int(s) for s in mrope_section)
        # Same axis masks as the fused kernel: temporal pairs are the default,
        # height and width take the interleaved slots.
        h_mask = ((pairs % 3) == 1) & (pairs <= 3 * section[1])
        w_mask = ((pairs % 3) == 2) & (pairs <= 3 * section[2])
        cos_axis = torch.zeros((num_tokens, quarter), dtype=cos.dtype, device=tensor.device)
        sin_axis = torch.zeros_like(cos_axis)
        for axis, mask in enumerate((~(h_mask | w_mask), h_mask, w_mask)):
            # A 3-D cache already carries the axis as its leading dimension
            # (`cache[positions]` keeps it); a 2-D cache is indexed by position.
            if cos.dim() == 3:
                cos_rows, sin_rows = cos[axis], sin[axis]
            else:
                cos_rows, sin_rows = cos[positions[axis]], sin[positions[axis]]
            cos_axis = cos_axis + torch.where(
                mask[None, :], cos_rows[:, :quarter], torch.zeros_like(cos_axis)
            )
            sin_axis = sin_axis + torch.where(
                mask[None, :], sin_rows[:, :quarter], torch.zeros_like(cos_axis)
            )
        cos, sin = cos_axis, sin_axis
    else:
        cos, sin = cos[:, :quarter], sin[:, :quarter]

    cos = cos[:, None, :]
    sin = sin[:, None, :]
    rotated_in = tensor[..., :half]
    first, second = rotated_in[..., :quarter], rotated_in[..., quarter:half]
    rotated_out = torch.cat((first * cos - second * sin, second * cos + first * sin), dim=-1)
    return torch.cat((rotated_out, tensor[..., half:]), dim=-1)


def _supports_fused_pre_indexer(
    rotary_emb: nn.Module,
    head_dim: int,
    num_kv_heads: int,
    compress_ratio: int,
) -> bool:
    """The fused pre-indexer is a Triton kernel; NPU always takes the unfused path."""
    del rotary_emb, head_dim, num_kv_heads, compress_ratio
    return False


class QSAIndexer(nn.Module):
    """Replicated Q/K projection plus paged, weight-free QSA selection.

    ``prefix`` must be the checkpoint's indexer prefix, normally
    ``model.layers.N.self_attn.indexer``.  Consequently the trainable names are
    ``index_qk_proj``, ``q_layernorm`` and ``k_layernorm`` under that prefix.
    """

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        config: Qwen3_8FlashNextTextConfig,
        layer_id: int,
        rotary_emb: nn.Module,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        if vllm_config.cache_config is None:
            raise ValueError("QSA requires a paged KV cache")
        if vllm_config.model_config.dtype != torch.bfloat16:
            raise NotImplementedError("Qwen3.8-Flash-Next QSA currently requires BF16")

        self.layer_id = int(layer_id)
        self.index_n_heads = int(config.indexer_n_heads)
        self.index_kv_heads = int(config.indexer_kv_heads)
        self.index_head_dim = int(config.indexer_head_dim)
        self.token_topk = int(config.indexer_budget)
        self.compress_ratio = int(config.indexer_compress_ratio)
        self.rotary_emb = rotary_emb
        self.use_fused_pre_indexer = _supports_fused_pre_indexer(
            rotary_emb,
            self.index_head_dim,
            self.index_kv_heads,
            self.compress_ratio,
        )
        self.prefix = prefix
        # MTP step 0 selects the target-aligned rows; later steps reuse them
        # while continuing to update the QSA side cache.
        self.skip_topk = False

        self.index_qk_proj = ReplicatedLinear(
            int(config.hidden_size),
            (self.index_n_heads + self.index_kv_heads) * self.index_head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.index_qk_proj" if prefix else "index_qk_proj",
        )
        self.q_layernorm = GemmaRMSNorm(
            self.index_head_dim,
            eps=float(getattr(config, "rms_norm_eps", 1e-6)),
        )
        self.k_layernorm = GemmaRMSNorm(
            self.index_head_dim,
            eps=float(getattr(config, "rms_norm_eps", 1e-6)),
        )

        cache_config = vllm_config.cache_config
        cache_prefix = f"{prefix}." if prefix else ""
        self.raw_key_cache = QSAKeyStateCache(
            head_size=self.index_head_dim,
            dtype=torch.bfloat16,
            # The packed int64 position view reads misaligned rows on this NPU
            # page layout and feeds garbage indices into the rope cache (the
            # device then traps with "index out of range ... bounds 1048576").
            # Positions are instead derived from the live `positions` tensor.
            cache_rope_positions=False,
            prefix=f"{cache_prefix}raw_key_cache",
            cache_config=cache_config,
            compress_ratio=self.compress_ratio,
            vllm_config=vllm_config,
        )
        self.compressed_key_cache = QSACompressedKeyCache(
            head_size=self.index_head_dim,
            dtype=torch.bfloat16,
            compress_ratio=self.compress_ratio,
            prefix=f"{cache_prefix}compressed_key_cache",
            cache_config=cache_config,
            vllm_config=vllm_config,
        )

    @property
    def output_width(self) -> int:
        return self.token_topk + self.compress_ratio - 1

    def _metadata(
        self,
    ) -> tuple[QSAForwardMetadata, QSAForwardMetadata] | None:
        metadata = get_forward_context().attn_metadata
        if isinstance(metadata, list):
            metadata = metadata[0]
        if not isinstance(metadata, dict):
            return None
        raw = metadata.get(self.raw_key_cache.prefix)
        if raw is None:
            # The raw-key ring is not described by the Ascend metadata yet; the
            # forward then falls back to its no-metadata path.
            return None
        compressed = cast(
            QSAForwardMetadata, metadata[self.compressed_key_cache.prefix]
        )
        if raw.num_actual_tokens != compressed.num_actual_tokens:
            raise RuntimeError("QSA side-cache metadata token counts disagree")
        if not raw.logical_positions.is_cuda and (
            not torch.equal(raw.logical_positions, compressed.logical_positions)
        ):
            raise RuntimeError("QSA side-cache metadata positions disagree")
        return raw, compressed

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return fixed-width request-relative token indices padded with ``-1``."""

        metadata = self._metadata()
        if metadata is None:
            # Preserve step-0 indices when later MTP steps reuse the buffer.
            if self.skip_topk and out is not None:
                return out
            result = torch.full(
                (hidden_states.shape[0], self.output_width),
                -1,
                dtype=torch.int32,
                device=hidden_states.device,
            )
            if out is not None:
                out.copy_(result)
                return out
            return result

        from .ops.qsa import (
            qsa_compress_groups_with_ratio,
            qsa_select_paged_tokens,
            qsa_store_cache_rows,
        )

        raw_metadata, compressed_metadata = metadata
        num_tokens = raw_metadata.num_actual_tokens
        hidden_states = hidden_states[:num_tokens]
        positions = positions[..., :num_tokens]

        # Q/K projection
        projected_qk, _ = self.index_qk_proj(hidden_states)
        projected_q, raw_keys = projected_qk.split(
            (
                self.index_n_heads * self.index_head_dim,
                self.index_kv_heads * self.index_head_dim,
            ),
            dim=-1,
        )
        raw_key_state_cache = self.raw_key_cache
        compressed_key_cache = self.compressed_key_cache.kv_cache

        if self.use_fused_pre_indexer:
            q = projected_q.new_empty(
                num_tokens,
                self.index_n_heads,
                self.index_head_dim,
            )
            qsa_pre_indexer(
                projected_q,
                raw_keys,
                positions,
                self.rotary_emb.cos_sin_cache,
                self.q_layernorm.weight,
                self.k_layernorm.weight,
                self.q_layernorm.variance_epsilon,
                q,
                raw_key_state_cache.kv_cache,
                raw_metadata.slot_mapping,
                raw_metadata.block_table,
                raw_metadata.query_start_loc,
                raw_metadata.logical_positions,
                compressed_key_cache,
                compressed_metadata.slot_mapping,
                compressed_metadata.k_work_metadata,
                compress_ratio=self.compress_ratio,
                mrope_section=getattr(self.rotary_emb, "mrope_section", None),
                rope_pos_offset=(
                    raw_key_state_cache.rope_position_offset
                    if raw_key_state_cache.rope_position_cache is not None
                    else None
                ),
            )
        else:
            # Unfused reference path
            gemma_rmsnorm = _resolve_gemma_rmsnorm()

            q = projected_q.reshape(-1, self.index_n_heads, self.index_head_dim)
            q = gemma_rmsnorm(
                q.reshape(-1, self.index_head_dim),
                self.q_layernorm.weight,
                self.q_layernorm.variance_epsilon,
            ).reshape_as(q)
            q = apply_qsa_rope(self.rotary_emb, positions, q)
            _debug_sync("indexer-q")

            raw_key_cache = raw_key_state_cache.key_cache
            rope_position_cache = raw_key_state_cache.rope_position_cache
            if rope_position_cache is None:
                position_rows = raw_metadata.logical_positions.view(-1, 1, 1).expand(
                    -1, 1, 3
                )
            else:
                position_rows = canonical_qsa_rope_positions(positions).to(
                    device=raw_key_cache.device
                )
            pooled, first_positions = qsa_compress_groups_with_ratio(
                raw_keys.reshape(-1, 1, self.index_head_dim),
                position_rows,
                raw_key_cache,
                raw_metadata.block_table,
                raw_metadata.token_to_req,
                raw_metadata.query_start_loc,
                raw_metadata.logical_positions,
                compressed_metadata.slot_mapping,
                self.compress_ratio,
                rope_position_cache,
            )
            compressed_keys = gemma_rmsnorm(
                pooled.reshape(-1, self.index_head_dim),
                self.k_layernorm.weight,
                self.k_layernorm.variance_epsilon,
            ).reshape(-1, 1, self.index_head_dim)
            if getattr(self.rotary_emb, "mrope_section", None):
                first_positions = first_positions.transpose(0, 1)
            else:
                first_positions = first_positions[:, 0]
            compressed_keys = apply_qsa_rope(
                self.rotary_emb,
                first_positions,
                compressed_keys,
            )
            _debug_sync("indexer-compress")
            qsa_store_cache_rows(
                compressed_key_cache,
                compressed_metadata.slot_mapping,
                compressed_keys,
            )
            qsa_store_cache_rows(
                raw_key_cache,
                raw_metadata.slot_mapping,
                raw_keys,
            )
            if rope_position_cache is not None:
                qsa_store_cache_rows(
                    rope_position_cache,
                    raw_metadata.slot_mapping,
                    position_rows,
                )
            _debug_sync("indexer-store")

        if self.skip_topk:
            if out is None:
                raise RuntimeError("QSA top-k reuse requires an output buffer")
            return out

        # Score compressed keys, select blocks, then expand them to token indices.
        return qsa_select_paged_tokens(
            q,
            compressed_key_cache,
            compressed_metadata.block_table,
            compressed_metadata.token_to_req,
            compressed_metadata.logical_positions,
            compressed_metadata.seq_lens,
            self.token_topk,
            self.compress_ratio,
            out,
        )


__all__ = ["QSAIndexer", "apply_qsa_rope"]
