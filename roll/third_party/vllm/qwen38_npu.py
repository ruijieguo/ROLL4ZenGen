"""Register Qwen3.8-Flash-Next with a vLLM build that ships no such model.

The CUDA image baked the model package into `vllm/models/qwen3_8_flash_next/`
and patched `vllm/transformers_utils/config.py` directly. Upstream
`vllm-ascend` has neither, so this module wires the vendored package
(`roll.third_party.vllm.models.qwen3_8_flash_next`) into the two registries
vLLM consults at load time:

* `vllm.transformers_utils.config._CONFIG_REGISTRY` — `model_type` → config class
* `vllm.model_executor.models.registry.ModelRegistry` — `architectures` entry → model class

`install()` is idempotent and a no-op off NPU.
"""

from __future__ import annotations

import dataclasses
import inspect
import logging
import os
import sys

import numpy as np
import torch

logger = logging.getLogger(__name__)

PACKAGE = "roll.third_party.vllm.models.qwen3_8_flash_next"

CONFIG_TYPES = {
    "qwen3_8_flash_next": "Qwen3_8FlashNextConfig",
    "qwen3_8_flash_next_text": "Qwen3_8FlashNextTextConfig",
    "qwen4_exp": "Qwen4ExpConfig",
    "qwen4_exp_text": "Qwen4ExpTextConfig",
}

# Both the public family name and the checkpoint's own architecture string are
# mapped to the same NPU implementation.
ARCHITECTURES = {
    "Qwen3_8FlashNextForCausalLM": f"{PACKAGE}.npu.model:Qwen3_8FlashNextForCausalLM",
    "Qwen3_8FlashNextForConditionalGeneration":
        f"{PACKAGE}.npu.model:Qwen3_8FlashNextForConditionalGeneration",
    "Qwen4ExpForCausalLM": f"{PACKAGE}.npu.model:Qwen3_8FlashNextForCausalLM",
    "Qwen4ExpForConditionalGeneration":
        f"{PACKAGE}.npu.model:Qwen3_8FlashNextForConditionalGeneration",
}

_installed = False


def _is_npu() -> bool:
    from vllm.platforms import current_platform

    checker = getattr(current_platform, "is_npu", None)
    if callable(checker):
        try:
            return bool(checker())
        except Exception:  # noqa: BLE001
            return False
    return getattr(current_platform, "device_type", "") == "npu"


def install(force: bool = False) -> bool:
    """Register the vendored model. Returns True when it was wired this call."""
    global _installed
    if _installed:
        return False
    if not force and not _is_npu():
        return False

    import importlib

    package = importlib.import_module(PACKAGE)
    if not getattr(package, "_config_module_alias_ready", None):
        # __init__ performs the alias registration; importing it is enough.
        pass
    config_module = importlib.import_module(f"{PACKAGE}.config")

    from vllm.transformers_utils.config import _CONFIG_REGISTRY
    from vllm.model_executor.models.registry import ModelRegistry

    try:
        from transformers import AutoConfig

        register_config = AutoConfig.register
    except Exception:  # noqa: BLE001
        register_config = None

    for model_type, class_name in CONFIG_TYPES.items():
        config_class = getattr(config_module, class_name, None)
        if config_class is None:
            logger.warning("qwen38 npu: %s missing from the vendored config", class_name)
            continue
        _CONFIG_REGISTRY[model_type] = config_class
        # vLLM's ModelConfig validates the checkpoint model_type through
        # Transformers, so both registries have to know the same classes.
        if register_config is not None:
            try:
                register_config(model_type, config_class, exist_ok=True)
            except Exception:  # noqa: BLE001
                logger.exception("qwen38 npu: transformers rejected %s", model_type)

    for arch, target in ARCHITECTURES.items():
        ModelRegistry.register_model(arch, target)

    _patch_kv_cache_spec_enumeration()
    _patch_page_size_unification()
    _patch_kernel_block_sizes()
    _patch_ple_model_inputs()
    _patch_gdn_decay_scale()
    _patch_gdn_output_projection()
    _installed = True
    logger.info("qwen38 npu: registered %d config types and %d architectures",
                len(CONFIG_TYPES), len(ARCHITECTURES))
    return True


def _patch_gdn_output_projection() -> None:
    """Run GDN's gated norm + output projection in torch on this port.

    The fused AscendC path leaves this layer's output 1.7-2.1x larger than the
    Megatron reference at identical inputs, while the recurrence upstream of it
    matches to cos 0.965. `QWEN38_GDN_TORCH_OUTPROJ=1` swaps the tail for the
    reference formulation (`RMSNorm(x) * w * sigmoid(z)` then the row-parallel
    projection) so the two can be compared directly.
    """
    if os.environ.get("QWEN38_GDN_TORCH_OUTPROJ") != "1":
        return
    try:
        from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
            QwenGatedDeltaNetAttention,
        )
    except Exception:  # noqa: BLE001
        logger.exception("qwen38 npu: cannot reach the GDN attention class")
        return
    original = QwenGatedDeltaNetAttention._output_projection
    if getattr(original, "_qwen38_torch", False):
        return

    def _output_projection(self, core_attn_out, z, output, num_tokens):
        x = core_attn_out.float().reshape(-1, self.head_v_dim)
        variance = x.pow(2).mean(dim=-1, keepdim=True)
        normalized = x * torch.rsqrt(variance + self.layer_norm_epsilon)
        normalized = normalized * self.norm.weight.float()
        normalized = normalized * torch.sigmoid(z.float().reshape(-1, self.head_v_dim))
        projected = self.out_proj(normalized.reshape(num_tokens, -1).to(output.dtype))
        output.copy_(projected)
        dump = os.environ.get("QWEN38_NPU_DUMP")
        scope = str(getattr(self, "prefix", "") or getattr(self, "layer_name", ""))
        if dump and scope.endswith("layers.0.linear_attn"):
            from vllm.distributed import get_tensor_model_parallel_rank

            tag = get_tensor_model_parallel_rank()
            for name, value in (("core", core_attn_out), ("z", z),
                                ("out", projected)):
                torch.save(
                    value.detach().to("cpu", torch.bfloat16),
                    os.path.join(dump, f"selfcheck-{name}.tp{tag}.pt"),
                )
        return output

    _output_projection._qwen38_torch = True
    QwenGatedDeltaNetAttention._output_projection = _output_projection
    logger.info("qwen38 npu: GDN output projection uses the torch formulation")


def _patch_gdn_decay_scale() -> None:
    """Optionally rescale GDN's log-decay, to probe the kernel's exponent base.

    `fused_gdn_gating` returns `g = -exp(A) * softplus(a + dt_bias)` in natural
    log units; whether the recurrence applies `exp(g)` or `exp2(g)` is decided
    inside the fused kernel. `QWEN38_GDN_DECAY_SCALE` multiplies g before it
    reaches that kernel so both conventions can be compared against a reference.
    """
    raw = os.environ.get("QWEN38_GDN_DECAY_SCALE")
    if not raw:
        return
    factor = float(raw)
    try:
        from vllm_ascend.ops.gdn import DeviceOperator
    except Exception:  # noqa: BLE001
        logger.exception("qwen38 npu: cannot reach DeviceOperator for decay scaling")
        return
    original = DeviceOperator.fused_gdn_gating
    if getattr(original, "_qwen38_scaled", False):
        return

    def fused_gdn_gating(*args, **kwargs):  # noqa: ANN001
        g, beta = original(*args, **kwargs)
        return g * factor, beta

    fused_gdn_gating._qwen38_scaled = True
    DeviceOperator.fused_gdn_gating = staticmethod(fused_gdn_gating)
    logger.info("qwen38 npu: GDN log-decay scaled by %s", factor)


def _patch_kernel_block_sizes() -> None:
    """Turn `MultipleOf` block-size markers into plain ints.

    `FlashAttentionBackend` answers `get_supported_kernel_block_sizes()` with a
    `MultipleOf` marker for hybrid models, but vllm-ascend's
    `_reshape_kv_cache_tensors` divides by that value
    (`spec.block_size // block_size`), and the marker implements no operators.
    Widening the marker to its base keeps the division well-defined.
    """
    try:
        from vllm.v1.attention.backend import AttentionBackend
    except Exception:  # noqa: BLE001
        return

    def coerce(cls) -> None:
        for base in (cls, *_runner_descendants(cls)):
            if "get_supported_kernel_block_sizes" not in base.__dict__:
                continue
            original = getattr(base, "get_supported_kernel_block_sizes")
            if getattr(original, "_qwen38_int", False):
                continue

            def get_supported_kernel_block_sizes(*args, _fn=original, **kwargs):
                sizes = _fn(*args, **kwargs)
                return [getattr(size, "base", size) for size in sizes]

            get_supported_kernel_block_sizes._qwen38_int = True
            setattr(base, "get_supported_kernel_block_sizes",
                    staticmethod(get_supported_kernel_block_sizes))

    coerce(AttentionBackend)


def _raw_input_ids(runner, num_tokens: int):
    """Recover the scheduled token ids the runner turned into embeddings."""
    buffer = getattr(runner, "input_ids", None)
    if buffer is None:
        return None
    gpu = getattr(buffer, "gpu", buffer)
    try:
        ids = gpu[:num_tokens]
    except Exception:  # noqa: BLE001
        return None
    return ids if ids.numel() == num_tokens else None


def _ple_model_inputs(runner, input_ids, positions, inputs_embeds=None):
    """PLE inputs for the model forward, or None when unneeded.

    vllm-ascend 0.23's runner has no `_maybe_add_ngram_kwargs` hook (that lives
    only in the CUDA fork), and it hands the model pre-computed embeddings, so
    the raw token ids are recovered here as well. The n-gram context is the
    `ngram_size - 1` tokens preceding each request's current chunk, read from
    the batch's token history.
    """
    model_config = getattr(runner, "model_config", None)
    config = getattr(model_config, "hf_text_config", None)
    if config is None or not getattr(config, "ple_layer_ids", None):
        return None
    context_len = int(getattr(config, "ngram_size", 0) or 0) - 1
    if context_len <= 0:
        return None
    probe = inputs_embeds if inputs_embeds is not None else (
        positions if positions is not None else input_ids
    )
    if probe is None:
        return None
    device = probe.device
    num_tokens = int(probe.shape[0])
    eos = int(getattr(config, "eos_token_id", 0) or 0)

    extra: dict[str, object] = {}
    if input_ids is None:
        recovered = _raw_input_ids(runner, num_tokens)
        if recovered is None:
            return None
        extra["input_ids"] = recovered
        input_ids = recovered

    query_start_loc = getattr(runner, "query_start_loc", None)
    batch = getattr(runner, "input_batch", None)
    num_reqs = int(getattr(batch, "num_reqs", 0) or 0)
    if query_start_loc is None or num_reqs <= 0:
        # Profiling / dummy run: one implicit request starting at 0, so the
        # in-chunk predecessors already form a correct context on their own.
        extra.update(
            query_start_loc=torch.tensor(
                [0, num_tokens], dtype=torch.int32, device=device
            ),
            ngram_context=torch.full(
                (1, context_len), eos, dtype=torch.int32, device=device
            ),
        )
        return extra

    qsl = query_start_loc.gpu[: num_reqs + 1]
    starts = _chunk_start_positions(positions, qsl, batch, num_reqs)
    context = _ngram_from_req_states(runner, batch, num_reqs, context_len, eos, device)
    if context is None and starts is not None:
        context = _ngram_from_history(batch, input_ids, qsl, starts, num_reqs,
                                      context_len, eos, device)
    if context is None:
        history = getattr(batch, "token_ids_cpu", None)
        context = np.full((num_reqs, context_len), eos, dtype=np.int32)
        if history is not None and starts is not None:
            for row, start in enumerate(starts):
                low = max(0, start - context_len)
                if start > low:
                    context[row, context_len - (start - low) :] = history[row, low:start]
        context = torch.from_numpy(context).to(device)
    extra.update(
        query_start_loc=qsl,
        ngram_context=context,
    )
    return extra


_PLE_TOKEN_HISTORY: dict[object, dict[int, int]] = {}


def _ngram_from_history(batch, input_ids, qsl, starts, num_reqs, context_len,
                        eos, device):
    """Track the tokens we are fed and read the context back out of them.

    vllm-ascend 0.23 runs `vllm/v1/worker/gpu_model_runner.py`, whose InputBatch
    keeps only the prompt in `token_ids_cpu` and has no `req_states`: sampled
    tokens never show up there. Every forward is handed the token stream itself,
    so the predecessors can be recorded here and looked up by absolute position.
    """
    req_ids = getattr(batch, "req_ids", None)
    if req_ids is None or input_ids is None:
        return None
    qsl_cpu = qsl.to("cpu", torch.int64).tolist()
    ids_cpu = input_ids[: qsl_cpu[-1]].to("cpu", torch.int64).tolist()
    for row in range(num_reqs):
        store = _PLE_TOKEN_HISTORY.setdefault(req_ids[row], {})
        seg = ids_cpu[qsl_cpu[row]:qsl_cpu[row + 1]]
        base = starts[row]
        for offset, token in enumerate(seg):
            store[base + offset] = int(token)
        if len(store) > 8:
            for stale in sorted(store)[:-8]:
                del store[stale]

    context = np.full((num_reqs, context_len), eos, dtype=np.int32)
    for row in range(num_reqs):
        store = _PLE_TOKEN_HISTORY.get(req_ids[row], {})
        for i, offset in enumerate(range(-context_len, 0)):
            token = store.get(starts[row] + offset)
            if token is not None:
                context[row, i] = token
    return torch.from_numpy(context).to(device)


def _ngram_from_req_states(runner, batch, num_reqs, context_len, eos, device):
    """The n-gram predecessors straight from the engine's per-request tokens.

    `InputBatch.token_ids_cpu` only holds the prompt: tokens sampled during
    decode are never written back into it, so reading the history from there
    fed the PLE layer stale ids (and -1 past the prompt's end). `RequestState`
    keeps the full token list, which is what the reference model-state uses.
    """
    req_states = getattr(runner, "req_states", None)
    if req_states is None:
        print("[qwen38_ple] ngram source=batch (runner has no req_states)",
              flush=True)
        return None
    try:
        request_indices = batch.idx_mapping[:num_reqs].long()
        end = req_states.num_computed_tokens.gpu[request_indices].long()
        offsets = torch.arange(-context_len, 0, dtype=torch.int64, device=end.device)
        token_indices = end.unsqueeze(1) + offsets
        valid = token_indices >= 0
        tokens = req_states.all_token_ids.gpu[
            request_indices.unsqueeze(1), token_indices.clamp_min(0)
        ].long()
        tokens = torch.where(valid, tokens, torch.full_like(tokens, eos))
        sample = tokens[0].tolist() if tokens.numel() else []
        print(f"[qwen38_ple] ngram source=req_states end={end.tolist()} sample={sample}",
              flush=True)
        return tokens.to(device=device, dtype=torch.int32)
    except Exception as exc:  # noqa: BLE001 - fall back to the prompt-only buffer
        print(f"[qwen38_ple] ngram source=batch (req_states failed: "
              f"{type(exc).__name__}: {exc})", flush=True)
        return None


def _chunk_start_positions(positions, qsl, batch, num_reqs):
    """Absolute index of each request's first token in this chunk."""
    if positions is not None and positions.dim() == 1:
        values = positions[qsl[:-1].long()].to("cpu", torch.int64).reshape(-1)
        return [int(value) for value in values.tolist()]
    # 2-D / padded position buffers cannot be indexed per token: recover the
    # chunk start from the batch's computed-token counters instead.
    computed = getattr(batch, "num_computed_tokens_cpu", None)
    if computed is None:
        return None
    computed_rows = torch.as_tensor(
        np.asarray(computed)[:num_reqs], dtype=torch.int64
    )
    # `num_computed_tokens` counts the tokens already in context, so the chunk's
    # first token sits exactly at that absolute position. Subtracting the
    # segment length here shifted every decode step back by one token (and ran
    # past the filled part of token_ids_cpu, which pads with -1).
    starts = computed_rows
    return [max(0, int(value)) for value in starts.tolist()]


def _wrap_runner_ple_inputs(cls) -> None:
    """Inject PLE inputs into the runner's model-forward call."""
    original = cls._model_forward
    if getattr(original, "_qwen38_ple", False):
        return
    signature = inspect.signature(original)

    def _model_forward(self, *args, **kwargs):  # noqa: ANN001
        try:
            bound = signature.bind(self, *args, **kwargs)
        except TypeError:
            return original(self, *args, **kwargs)
        extra = _ple_model_inputs(
            self,
            bound.arguments.get("input_ids"),
            bound.arguments.get("positions"),
            bound.arguments.get("inputs_embeds"),
        )
        if not extra:
            return original(self, *args, **kwargs)
        named = {k: v for k, v in extra.items() if k in signature.parameters}
        bound.arguments.update(named)
        remaining = {k: v for k, v in extra.items() if k not in named}
        if remaining:
            var_kw = next(
                (
                    name
                    for name, parameter in signature.parameters.items()
                    if parameter.kind is inspect.Parameter.VAR_KEYWORD
                ),
                None,
            )
            if var_kw is None:
                return original(self, *args, **kwargs)
            forwarded = dict(bound.arguments.get(var_kw) or {})
            forwarded.update(
                {k: v for k, v in remaining.items() if k not in forwarded}
            )
            bound.arguments[var_kw] = forwarded
        return original(*bound.args, **bound.kwargs)

    _model_forward._qwen38_ple = True
    cls._model_forward = _model_forward


def _probe_fused_weights(self, path: str):
    """Load a fused-name stream into the live model and report per-param drift.

    `collective_rpc` may hand this to either the worker or its model runner,
    so resolve the runner from `self` when it is the latter.
    """
    import torch

    runner = getattr(self, "model_runner", self)
    model = runner.model
    items = [(name, tensor) for name, tensor in torch.load(path, weights_only=True)]

    def param_for(name: str):
        stripped = name
        for prefix in ("model.language_model.", "model."):
            if stripped.startswith(prefix):
                stripped = stripped[len(prefix):]
                break
        for candidate_name, candidate in model.named_parameters():
            if candidate_name == stripped or candidate_name.endswith("." + stripped):
                return candidate_name, candidate
        return None, None

    before = {}
    rows = []
    for name, tensor in items:
        param_name, param = param_for(name)
        rows.append({"name": name, "param": param_name,
                     "stream_shape": list(tensor.shape),
                     "param_shape": None if param is None else list(param.shape)})
        if param is not None:
            before[param_name] = param.detach().clone()

    model.load_weights(iter(items))

    for row in rows:
        param_name = row["param"]
        if param_name is None:
            continue
        _, param = param_for(row["name"])
        drift = float((param.detach() - before[param_name]).abs().max())
        row["max_abs_drift"] = drift
        row["identical"] = drift == 0.0
    return rows


def _probe_repack(self):
    """Mimic the weight-update hook on a live engine and report memory.

    Installs the update gate and runs the same post-load processing ROLL runs
    after a weight update, so the caller can check that generation still matches
    the pre-update logits.
    """
    import torch

    import roll.third_party.vllm.worker as roll_worker
    from roll.third_party.vllm.compat import process_weights_after_loading

    runner = getattr(self, "model_runner", self)
    model = runner.model
    model_config = runner.vllm_config.model_config

    def mem():
        free, total = torch.npu.mem_get_info()
        return {
            "free_gib": round(free / 2**30, 2),
            "live_gib": round(torch.npu.memory_allocated() / 2**30, 2),
            "reserved_gib": round(torch.npu.memory_reserved() / 2**30, 2),
            "total_gib": round(total / 2**30, 2),
        }

    rows = []
    moe_modules = 0
    for name, module in model.named_modules():
        w13 = getattr(module, "w13_weight", None)
        if w13 is None:
            continue
        moe_modules += 1
        if moe_modules <= 2:
            rows.append({
                "module": name,
                "w13_shape": list(w13.shape),
                "w13_stride": list(w13.stride()),
                "w2_shape": None if getattr(module, "w2_weight", None) is None
                else list(module.w2_weight.shape),
            })

    before = mem()
    error = None
    try:
        roll_worker.patch_ascend_moe_repack_scratch()
        roll_worker._skip_ascend_moe_repack = True
        process_weights_after_loading(model, model_config, torch.device("npu"))
    except Exception as exc:  # noqa: BLE001 - the probe reports instead of raising
        error = f"{type(exc).__name__}: {exc}"
    after = mem()
    return {"moe_modules": moe_modules, "params": rows,
            "before": before, "after": after, "error": error}


def _install_weight_sync_probe(cls, fn) -> None:
    if not hasattr(cls, "qwen38_probe_fused_load"):
        cls.qwen38_probe_fused_load = fn
    if not hasattr(cls, "qwen38_probe_repack"):
        cls.qwen38_probe_repack = _probe_repack


def _patch_worker_weight_probe() -> None:
    try:
        from vllm_ascend.worker.worker import NPUWorker
    except Exception:  # noqa: BLE001 - non-ascend platforms simply skip this
        return
    _install_weight_sync_probe(NPUWorker, _probe_fused_weights)
    for sub in _runner_descendants(NPUWorker):
        _install_weight_sync_probe(sub, _probe_fused_weights)


def _patch_ple_model_inputs() -> None:
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner

    _wrap_runner_ple_inputs(GPUModelRunner)
    for sub in _runner_descendants(GPUModelRunner):
        _wrap_runner_ple_inputs(sub)
    _install_weight_sync_probe(GPUModelRunner, _probe_fused_weights)
    for sub in _runner_descendants(GPUModelRunner):
        _install_weight_sync_probe(sub, _probe_fused_weights)
    _patch_worker_weight_probe()


def _runner_descendants(cls):
    for sub in cls.__subclasses__():
        yield sub
        yield from _runner_descendants(sub)


def _wrap_runner_specs(cls) -> None:
    """Add QSA layers to a runner's KV-cache spec dictionary."""
    original = cls.get_kv_cache_spec
    if getattr(original, "_qwen38_patched", False):
        return

    def get_kv_cache_spec(self, *args, **kwargs):  # noqa: ANN001
        specs = original(self, *args, **kwargs)
        model = getattr(self, "model", None)
        if model is None:
            return specs
        try:
            from roll.third_party.vllm.models.qwen3_8_flash_next.common.qsa_cache import (
                QSACompressedKeyCache,
                QSAKeyStateCache,
            )
            from roll.third_party.vllm.models.qwen3_8_flash_next.npu.qsa import (
                Qwen3_8FlashNextQSAAttention,
            )
        except Exception:  # noqa: BLE001 - package optional off this path
            return specs
        tracked = (Qwen3_8FlashNextQSAAttention, QSAKeyStateCache, QSACompressedKeyCache)
        context = self.vllm_config.compilation_config.static_forward_context
        ours = set()
        for _name, module in model.named_modules():
            if not isinstance(module, tracked):
                continue
            key = getattr(module, "layer_name", None) or getattr(module, "prefix", None)
            if not key:
                continue
            context.setdefault(key, module)
            if key not in specs:
                spec = module.get_kv_cache_spec(self.vllm_config)
                if spec:
                    specs[key] = spec
                    ours.add(key)
                    logger.info("qwen38 npu: registered KV cache spec for %s", key)
        if os.environ.get("QWEN38_NPU_DEBUG") == "1":
            try:
                with open("/tmp/qsa_specs.log", "a", encoding="utf-8") as handle:
                    for name, spec in specs.items():
                        handle.write(
                            f"spec {name} {type(spec).__name__} "
                            f"page={getattr(spec, 'page_size_bytes', '?')} "
                            f"block={getattr(spec, 'block_size', '?')}\n"
                        )
            except Exception:  # noqa: BLE001
                pass
        _pad_qsa_page_size(specs, ours)
        return specs

    get_kv_cache_spec._qwen38_patched = True
    cls.get_kv_cache_spec = get_kv_cache_spec


def _patch_page_size_unification() -> None:
    """Allow the QSA group to keep its own page size.

    vLLM raises when per-layer page sizes cannot be unified by growing
    ``block_size`` (``kv_cache_utils.unify_kv_cache_spec_page_size``). Our QSA
    page size is fixed by ``block_size × num_kv_heads × head_size × dtype`` and
    must not change, because ``attn_metadata.slot_mapping`` is built with the
    global block size. Keeping the spec as-is lets each KV-cache group carry its
    own page size instead of raising.
    """
    from vllm.v1.core import kv_cache_utils

    if getattr(kv_cache_utils.unify_kv_cache_spec_page_size, "_qwen38_patched", False):
        return
    original = kv_cache_utils.unify_kv_cache_spec_page_size

    def unify_kv_cache_spec_page_size(specs):
        try:
            return original(specs)
        except NotImplementedError:
            logger.info("qwen38 npu: keeping per-group page sizes (%d layers)",
                        len(specs))
            return specs

    unify_kv_cache_spec_page_size._qwen38_patched = True
    kv_cache_utils.unify_kv_cache_spec_page_size = unify_kv_cache_spec_page_size


def _pad_qsa_page_size(specs, ours) -> None:
    """Pad QSA pages to the largest other page so every page size matches.

    Mamba/GDN state pages are independent of ``block_size``
    (``sum(prod(shape) * dtype_size)``), so they cannot be unified with a
    block-based attention page by growing ``block_size`` — vLLM asserts a single
    uniform page size. Padding our allocation up to that page makes the sizes
    equal without touching ``block_size``, which ``slot_mapping`` depends on.
    """
    others = [spec.page_size_bytes for key, spec in specs.items() if key not in ours]
    if not others or not ours:
        return
    target = max(others)
    for key in ours:
        spec = specs.get(key)
        if spec is None:
            continue
        real = getattr(spec, "real_page_size_bytes", spec.page_size_bytes)
        if target < real or target == spec.page_size_bytes:
            continue
        if hasattr(spec, "shapes") and hasattr(spec, "head_size"):
            # Ring specs carry extra fields that dataclasses.replace drops.
            specs[key] = type(spec)(
                block_size=spec.block_size,
                num_kv_heads=spec.num_kv_heads,
                head_size=spec.head_size,
                head_size_v=getattr(spec, "head_size_v", 0),
                dtype=spec.dtype,
                page_size_padded=target,
            )
        else:
            specs[key] = dataclasses.replace(spec, page_size_padded=target)
        logger.info("qwen38 npu: padded %s page %s -> %s", key,
                    spec.page_size_bytes, target)


def _patch_kv_cache_spec_enumeration() -> None:
    """Make the runner see QSA layers it would otherwise skip."""
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner

    _wrap_runner_specs(GPUModelRunner)
    patch_loaded_runners()


def patch_loaded_runners() -> None:
    """Wrap every already-imported runner subclass (vllm-ascend's NPU runner).

    Called again from the QSA layer at build time: importing the ascend runner
    inside `install()` (which runs while engine args are parsed) triggers a
    circular import inside vllm_ascend.
    """
    try:
        from vllm.v1.worker.gpu_model_runner import GPUModelRunner
    except Exception:  # noqa: BLE001
        return

    for sub in _runner_descendants(GPUModelRunner):
        _wrap_runner_specs(sub)
        _wrap_runner_ple_inputs(sub)


__all__ = ["install", "CONFIG_TYPES", "ARCHITECTURES", "PACKAGE"]
