"""Unit tests for R4: one_optimizer_step_per_rollout, resume_weights_only_hf, HF publish/cleanup."""

from __future__ import annotations

import concurrent.futures
import copy
import dataclasses
import importlib
import importlib.util
import json
import os
import sys
import threading
import time
import types
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

ROLL_ROOT = Path(__file__).resolve().parents[2]


def _attach_fake_logger(worker: Any, logger: Any) -> None:
    if isinstance(getattr(type(worker), "logger", None), property):
        worker._logger = logger
    else:
        worker.logger = logger


def _make_stub_module(name: str, **attrs: Any) -> types.ModuleType:
    mod = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(mod, key, value)
    return mod


def _has_real_deps(*modules: str) -> bool:
    for mod in modules:
        existing = sys.modules.get(mod)
        if existing is not None:
            if getattr(existing, "__spec__", None) is None:
                return False
            continue
        try:
            if importlib.util.find_spec(mod) is None:
                return False
        except (ImportError, ValueError):
            return False
    return True


def _load_file_module(name: str, path: Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class _FakeLogger:
    def __init__(self):
        self.messages: list[tuple[str, str]] = []

    def info(self, msg, *args, **kwargs):
        self.messages.append(("info", str(msg)))

    def debug(self, msg, *args, **kwargs):
        self.messages.append(("debug", str(msg)))

    def warning(self, msg, *args, **kwargs):
        self.messages.append(("warning", str(msg)))

    def error(self, msg, *args, **kwargs):
        self.messages.append(("error", str(msg)))


class _FakeTimer:
    def __init__(self, *args, **kwargs):
        self.last = 0.01

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _f32_to_bf16_round_to_nearest_even(arr: np.ndarray) -> np.ndarray:
    """Round float32 values to bfloat16 grid represented in float32."""
    u32 = np.asarray(arr, dtype=np.float32).view(np.uint32)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounded = u32 + np.uint32(0x7FFF) + lsb
    bf16_bits = rounded & np.uint32(0xFFFF0000)
    return bf16_bits.view(np.float32).copy()


class _FakeStorage:
    def __init__(self, buf: np.ndarray):
        self._buf = buf

    def data_ptr(self) -> int:
        return int(self._buf.ctypes.data)


class _FakeTensor:
    """Minimal tensor double supporting view/slice/bf16 cast checks without torch."""

    def __init__(
        self,
        data: np.ndarray,
        dtype: str = "float32",
        device: str = "cpu",
        *,
        storage: _FakeStorage | None = None,
        storage_offset: int = 0,
        stride: tuple[int, ...] | None = None,
    ):
        self.dtype = dtype
        self.device = SimpleNamespace(type=device)
        if dtype == "bfloat16":
            self._data = _f32_to_bf16_round_to_nearest_even(data)
        else:
            self._data = np.asarray(data, dtype=np.float32)
        self._storage = storage if storage is not None else _FakeStorage(self._data)
        self._storage_offset = storage_offset
        self._stride = stride if stride is not None else tuple(s // self._data.itemsize for s in self._data.strides)

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self._data.shape)

    def numel(self) -> int:
        return int(self._data.size)

    def dim(self) -> int:
        return int(self._data.ndim)

    def is_contiguous(self) -> bool:
        return bool(self._data.flags["C_CONTIGUOUS"])

    def stride(self) -> tuple[int, ...]:
        return self._stride

    def storage_offset(self) -> int:
        return self._storage_offset

    def untyped_storage(self) -> _FakeStorage:
        return self._storage

    def detach(self) -> "_FakeTensor":
        return self

    def view(self, *shape: int) -> "_FakeTensor":
        arr = self._data.reshape(*shape)
        return _FakeTensor(
            arr,
            dtype=self.dtype,
            device=self.device.type,
            storage=self._storage,
            storage_offset=self._storage_offset,
        )

    def reshape(self, *shape: int) -> "_FakeTensor":
        return self.view(*shape)

    def cpu(self) -> "_FakeTensor":
        if self.device.type == "cpu":
            return self
        return _FakeTensor(self._data.copy(), dtype=self.dtype, device="cpu")

    def to(self, dtype: str | None = None, device: str | None = None) -> "_FakeTensor":
        target_dtype = self.dtype if dtype is None else dtype
        target_device = self.device.type if device is None else device
        return _FakeTensor(self._data, dtype=target_dtype, device=target_device)

    def __getitem__(self, item) -> "_FakeTensor":
        sliced = self._data[item]
        offset = self._storage_offset
        if isinstance(item, slice) and self.dim() == 1:
            start = 0 if item.start is None else item.start
            offset = self._storage_offset + start
        return _FakeTensor(
            sliced,
            dtype=self.dtype,
            device=self.device.type,
            storage=self._storage,
            storage_offset=offset,
        )


def _install_fake_torch(monkeypatch):
    def _equal(a, b) -> bool:
        return bool(
            a.shape == b.shape
            and a.dtype == b.dtype
            and np.array_equal(a._data, b._data)
        )

    def _no_grad(fn=None):
        if fn is None:
            return nullcontext()
        return fn

    fake_dist = _make_stub_module(
        "torch.distributed",
        ReduceOp=SimpleNamespace(MAX="MAX", SUM="SUM"),
        is_initialized=lambda: False,
        get_rank=lambda *a, **kw: 0,
        get_world_size=lambda *a, **kw: 1,
        barrier=lambda *a, **kw: None,
        all_gather_object=lambda out, obj: out.__setitem__(0, obj),
        all_reduce=lambda *a, **kw: None,
    )
    fake_torch = _make_stub_module(
        "torch",
        Tensor=_FakeTensor,
        float16="float16",
        float32="float32",
        bfloat16="bfloat16",
        long="long",
        int32="int32",
        int64="int64",
        nn=_make_stub_module("torch.nn", Module=object),
        distributed=fake_dist,
        equal=_equal,
        no_grad=_no_grad,
        tensor=lambda v, dtype=None, device="cpu": _FakeTensor(np.asarray(v, dtype=np.float32), dtype=dtype or "float32", device=str(device)),
        zeros=lambda *s, dtype="float32", device="cpu": _FakeTensor(np.zeros(s if len(s) != 1 or not isinstance(s[0], tuple) else s[0], dtype=np.float32), dtype=dtype, device=str(device)),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "torch.nn", fake_torch.nn)
    monkeypatch.setitem(sys.modules, "torch.distributed", fake_dist)
    return fake_torch, fake_dist


def _load_base_config_module(monkeypatch):
    if _has_real_deps("torch", "ray", "transformers"):
        if str(ROLL_ROOT) not in sys.path:
            sys.path.insert(0, str(ROLL_ROOT))
        return importlib.import_module("roll.configs.base_config")

    fake_logger = _FakeLogger()
    stubs = {
        "roll": _make_stub_module("roll"),
        "roll.configs": _make_stub_module("roll.configs"),
        "roll.configs.worker_config": _make_stub_module(
            "roll.configs.worker_config",
            WorkerConfig=type("WorkerConfig", (), {}),
            is_actor_infer_overlapping_with_any_cluster=lambda *a, **kw: False,
        ),
        "roll.platforms": _make_stub_module(
            "roll.platforms",
            current_platform=SimpleNamespace(ray_device_key="GPU"),
        ),
        "roll.utils": _make_stub_module("roll.utils"),
        "roll.utils.config_utils": _make_stub_module(
            "roll.utils.config_utils",
            calculate_megatron_dp_size=lambda *a, **kw: 1,
            validate_megatron_batch_size=lambda *a, **kw: None,
        ),
        "roll.utils.logging": _make_stub_module("roll.utils.logging", get_logger=lambda: fake_logger),
    }
    for name, mod in stubs.items():
        monkeypatch.setitem(sys.modules, name, mod)
    return _load_file_module("_test_r4_base_config", ROLL_ROOT / "roll" / "configs" / "base_config.py")


def _load_base_worker_module(monkeypatch):
    if _has_real_deps("torch", "ray", "transformers"):
        if str(ROLL_ROOT) not in sys.path:
            sys.path.insert(0, str(ROLL_ROOT))
        return importlib.import_module("roll.pipeline.base_worker")

    fake_torch, _ = _install_fake_torch(monkeypatch)
    fake_logger = _FakeLogger()

    class _FakeDispatch:
        ONE_TO_ALL = "ONE_TO_ALL"
        DP_MP_COMPUTE = "DP_MP_COMPUTE"

    class _FakeWorker:
        def __init__(self, worker_config=None):
            self.worker_config = worker_config
            self.pipeline_config = None
            self.worker_name = "actor_train-0"
            self.cluster_name = "actor_train"
            self.rank = 0
            self.local_rank = 0
            self.world_size = 1
            self.rank_info = SimpleNamespace(dp_rank=0, dp_size=1, tp_rank=0, tp_size=1, pp_rank=0, pp_size=1)
            self.logger = fake_logger

        def initialize(self, pipeline_config, *args, **kwargs):
            self.pipeline_config = pipeline_config
            model_name = self.worker_config.model_args.model_name_or_path
            if model_name:
                dm = sys.modules["roll.utils.checkpoint_manager"].download_model
                self.worker_config.model_args.model_name_or_path = dm(model_name)

    class _FakeDataProto:
        def __init__(self, batch=None, meta_info=None, non_tensor_batch=None):
            self.batch = batch
            self.meta_info = dict(meta_info or {})
            self.non_tensor_batch = dict(non_tensor_batch or {})

        def to(self, device):
            return self

    def _register(*args, **kwargs):
        def decorator(fn):
            fn._dispatch_mode = kwargs.get("dispatch_mode")
            return fn
        return decorator

    def _append_to_dict(target, src):
        for k, v in src.items():
            target.setdefault(k, []).append(v)

    def _flatten_sum(vals):
        return sum(vals)

    stubs = {
        "ray": _make_stub_module("ray", get=lambda x: x),
        "codetiming": _make_stub_module("codetiming", Timer=_FakeTimer),
        "tqdm": _make_stub_module("tqdm", tqdm=lambda it, **kw: it),
        "torch": fake_torch,
        "roll": _make_stub_module("roll"),
        "roll.configs": _make_stub_module("roll.configs"),
        "roll.configs.worker_config": _make_stub_module("roll.configs.worker_config", WorkerConfig=object),
        "roll.distributed": _make_stub_module("roll.distributed"),
        "roll.distributed.executor": _make_stub_module("roll.distributed.executor"),
        "roll.distributed.executor.worker": _make_stub_module("roll.distributed.executor.worker", Worker=_FakeWorker),
        "roll.distributed.scheduler": _make_stub_module("roll.distributed.scheduler"),
        "roll.distributed.scheduler.decorator": _make_stub_module(
            "roll.distributed.scheduler.decorator", Dispatch=_FakeDispatch, register=_register
        ),
        "roll.distributed.scheduler.protocol": _make_stub_module(
            "roll.distributed.scheduler.protocol", DataProto=_FakeDataProto
        ),
        "roll.distributed.strategy": _make_stub_module("roll.distributed.strategy"),
        "roll.distributed.strategy.factory": _make_stub_module(
            "roll.distributed.strategy.factory", create_strategy=lambda worker: None
        ),
        "roll.distributed.strategy.strategy": _make_stub_module(
            "roll.distributed.strategy.strategy", InferenceStrategy=object, TrainStrategy=object
        ),
        "roll.models": _make_stub_module("roll.models"),
        "roll.models.model_providers": _make_stub_module(
            "roll.models.model_providers",
            default_actor_model_provider=object(),
            default_diffusion_model_provider=object(),
            default_reward_model_provider=object(),
            default_value_model_provider=object(),
        ),
        "roll.platforms": _make_stub_module(
            "roll.platforms", current_platform=SimpleNamespace(device_type="cpu")
        ),
        "roll.utils": _make_stub_module("roll.utils"),
        "roll.utils.checkpoint_manager": _make_stub_module(
            "roll.utils.checkpoint_manager",
            download_model=lambda p, *a, **kw: p,
            get_latest_ckpt=lambda cfg: None,
        ),
        "roll.utils.context_managers": _make_stub_module(
            "roll.utils.context_managers",
            state_offload_manger=lambda **kw: nullcontext(),
            log_gpu_memory_usage=lambda **kw: None,
        ),
        "roll.utils.dynamic_batching": _make_stub_module(
            "roll.utils.dynamic_batching",
            make_mini_batch_iter_for_dynamic_batching=lambda data, epochs, ga_steps=1: iter([]),
        ),
        "roll.utils.functionals": _make_stub_module(
            "roll.utils.functionals",
            agg_loss=lambda **kw: None,
            append_to_dict=_append_to_dict,
            compute_approx_kl=lambda **kw: None,
            flatten_sum=_flatten_sum,
            masked_mean=lambda *a, **kw: None,
            postprocess_generate=lambda *a, **kw: None,
            reduce_metrics=lambda m: dict(m),
        ),
        "roll.utils.nccl_suspend": _make_stub_module(
            "roll.utils.nccl_suspend", resume_nccl_communicators=lambda: None
        ),
        "roll.utils.offload_states": _make_stub_module(
            "roll.utils.offload_states",
            OffloadStateType=SimpleNamespace(model_params="model_params", other_params="other_params"),
        ),
    }
    for name, mod in stubs.items():
        monkeypatch.setitem(sys.modules, name, mod)
    return _load_file_module("_test_r4_base_worker", ROLL_ROOT / "roll" / "pipeline" / "base_worker.py")


def _load_megatron_strategy_module(monkeypatch):
    if _has_real_deps("torch", "ray", "megatron", "mcore_adapter", "transformers"):
        if str(ROLL_ROOT) not in sys.path:
            sys.path.insert(0, str(ROLL_ROOT))
        return importlib.import_module("roll.distributed.strategy.megatron_strategy")

    fake_torch, fake_dist = _install_fake_torch(monkeypatch)
    fake_logger = _FakeLogger()

    class _AdapterInitError(RuntimeError):
        pass

    def _fake_agree_on_errors(local_error, local_payload=None):
        gathered_errors = [None] * fake_dist.get_world_size()
        gathered_payloads = [None] * fake_dist.get_world_size()
        fake_dist.all_gather_object(
            gathered_errors,
            None if local_error is None else f"{type(local_error).__name__}: {local_error}",
        )
        fake_dist.all_gather_object(gathered_payloads, local_payload)
        errors = [f"rank {r}: {e}" for r, e in enumerate(gathered_errors) if e]
        return errors, gathered_payloads

    fake_mpu = _make_stub_module(
        "megatron.core.mpu",
        get_data_parallel_rank=lambda: 0,
        get_data_parallel_world_size=lambda: 10,
        get_tensor_model_parallel_rank=lambda: 0,
        get_tensor_model_parallel_world_size=lambda: 1,
        get_pipeline_model_parallel_rank=lambda: 0,
        get_pipeline_model_parallel_world_size=lambda: 1,
        get_context_parallel_world_size=lambda: 1,
        get_context_parallel_rank=lambda: 0,
        get_data_parallel_group=lambda with_context_parallel=False: None,
    )
    stubs = {
        "ray": _make_stub_module("ray"),
        "ray.actor": _make_stub_module("ray.actor"),
        "codetiming": _make_stub_module("codetiming", Timer=_FakeTimer),
        "megatron": _make_stub_module("megatron"),
        "megatron.core": _make_stub_module(
            "megatron.core",
            DistributedDataParallel=lambda **kw: kw["module"],
            dist_checkpointing=_make_stub_module("megatron.core.dist_checkpointing"),
            mpu=fake_mpu,
            tensor_parallel=_make_stub_module("megatron.core.tensor_parallel"),
        ),
        "megatron.core.dist_checkpointing": _make_stub_module("megatron.core.dist_checkpointing"),
        "megatron.core.dist_checkpointing.strategies": _make_stub_module("megatron.core.dist_checkpointing.strategies"),
        "megatron.core.dist_checkpointing.strategies.fully_parallel": _make_stub_module(
            "megatron.core.dist_checkpointing.strategies.fully_parallel",
            FullyParallelLoadStrategyWrapper=object,
            FullyParallelSaveStrategyWrapper=lambda *a, **kw: object(),
        ),
        "megatron.core.dist_checkpointing.strategies.torch": _make_stub_module(
            "megatron.core.dist_checkpointing.strategies.torch", TorchDistSaveShardedStrategy=object
        ),
        "megatron.core.distributed": _make_stub_module(
            "megatron.core.distributed",
            DistributedDataParallelConfig=lambda **kw: SimpleNamespace(**kw),
            finalize_model_grads=lambda *a, **kw: None,
        ),
        "megatron.core.models": _make_stub_module("megatron.core.models"),
        "megatron.core.models.common": _make_stub_module("megatron.core.models.common"),
        "megatron.core.models.common.embeddings": _make_stub_module(
            "megatron.core.models.common.embeddings", RotaryEmbedding=object
        ),
        "megatron.core.optimizer": _make_stub_module(
            "megatron.core.optimizer", MegatronOptimizer=object, OptimizerConfig=object
        ),
        "megatron.core.packed_seq_params": _make_stub_module("megatron.core.packed_seq_params", PackedSeqParams=object),
        "megatron.core.pipeline_parallel": _make_stub_module(
            "megatron.core.pipeline_parallel", get_forward_backward_func=lambda: (lambda **kw: [])
        ),
        "megatron.core.tensor_parallel": _make_stub_module(
            "megatron.core.tensor_parallel",
            gather_from_tensor_model_parallel_region=lambda *a, **kw: None,
            reduce_from_tensor_model_parallel_region=lambda *a, **kw: None,
        ),
        "megatron.core.tensor_parallel.cross_entropy": _make_stub_module(
            "megatron.core.tensor_parallel.cross_entropy", vocab_parallel_cross_entropy=lambda *a, **kw: None
        ),
        "megatron.core.transformer": _make_stub_module("megatron.core.transformer"),
        "megatron.core.transformer.moe": _make_stub_module("megatron.core.transformer.moe"),
        "megatron.core.transformer.moe.moe_utils": _make_stub_module(
            "megatron.core.transformer.moe.moe_utils",
            clear_aux_losses_tracker=lambda: None,
            get_moe_layer_wise_logging_tracker=lambda: {},
            reduce_aux_losses_tracker_across_ranks=lambda *a, **kw: None,
            save_to_aux_losses_tracker=lambda *a, **kw: None,
        ),
        "megatron.core.transformer.moe.router_replay": _make_stub_module(
            "megatron.core.transformer.moe.router_replay",
            RouterReplay=object,
            RouterReplayAction=object,
        ),
        "megatron.core.transformer.multi_token_prediction": _make_stub_module(
            "megatron.core.transformer.multi_token_prediction", MTPLossLoggingHelper=object
        ),
        "transformers": _make_stub_module("transformers"),
        "transformers.utils": _make_stub_module("transformers.utils", is_peft_available=lambda: False),
        "mcore_adapter": _make_stub_module("mcore_adapter", TrainingArguments=object),
        "mcore_adapter.checkpointing": _make_stub_module(
            "mcore_adapter.checkpointing",
            generate_model_state_dict=lambda *a, **kw: {},
            get_checkpoint_dir=lambda *a, **kw: "",
            load_state_dict_from_checkpoint=lambda *a, **kw: {},
        ),
        "mcore_adapter.checkpoint_read_order": _make_stub_module(
            "mcore_adapter.checkpoint_read_order", patch_mcore_checkpoint_read_order=lambda: None
        ),
        "mcore_adapter.checkpoint_write": _make_stub_module(
            "mcore_adapter.checkpoint_write", streaming_save_strategy=lambda: object()
        ),
        "mcore_adapter.models": _make_stub_module("mcore_adapter.models"),
        "mcore_adapter.models.qwen4_exp": _make_stub_module("mcore_adapter.models.qwen4_exp"),
        "mcore_adapter.models.qwen4_exp.capabilities": _make_stub_module(
            "mcore_adapter.models.qwen4_exp.capabilities",
            validate_bounded_rl_token_statistics=lambda *a, **kw: None,
        ),
        "mcore_adapter.parallel_functions": _make_stub_module(
            "mcore_adapter.parallel_functions",
            context_parallel_gather=lambda *a, **kw: None,
            vocab_parallel_logprobs=lambda *a, **kw: None,
        ),
        "mcore_adapter.patcher": _make_stub_module(
            "mcore_adapter.patcher",
            patch_apply_aux_loss=lambda: None,
            patch_hybrid_optimizer=lambda: None,
            patch_megatron_preload_tensors_non_blocking=lambda **kw: None,
            patch_torch_find_nd_overlapping_shards=lambda: None,
            patch_torch_validate_global_plan=lambda: None,
        ),
        "mcore_adapter.trainer": _make_stub_module("mcore_adapter.trainer"),
        "mcore_adapter.trainer.utils": _make_stub_module(
            "mcore_adapter.trainer.utils",
            build_sharded_state_dict_metadata=lambda *a, **kw: {},
            get_megatron_lr_scheduler=lambda *a, **kw: SimpleNamespace(get_last_lr=lambda: [1e-6]),
        ),
        "roll": _make_stub_module("roll"),
        "roll.datasets": _make_stub_module("roll.datasets"),
        "roll.datasets.collator": _make_stub_module("roll.datasets.collator", collate_fn_to_dict_list=lambda x: x),
        "roll.distributed": _make_stub_module("roll.distributed"),
        "roll.distributed.executor": _make_stub_module("roll.distributed.executor"),
        "roll.distributed.executor.worker": _make_stub_module("roll.distributed.executor.worker", Worker=object),
        "roll.distributed.scheduler": _make_stub_module("roll.distributed.scheduler"),
        "roll.distributed.scheduler.protocol": _make_stub_module("roll.distributed.scheduler.protocol", DataProto=object),
        "roll.distributed.strategy": _make_stub_module("roll.distributed.strategy"),
        "roll.distributed.strategy.strategy": _make_stub_module(
            "roll.distributed.strategy.strategy", InferenceStrategy=object, TrainStrategy=object
        ),
        "roll.models": _make_stub_module("roll.models"),
        "roll.models.model_providers": _make_stub_module(
            "roll.models.model_providers",
            ADAPTER_INIT_STATE_ATTR="_adapter_init_state",
            actual_adapter_layout=lambda *a, **kw: {},
            default_processor_provider=lambda **kw: None,
            default_tokenizer_provider=lambda **kw: None,
            freeze_except_mtp=lambda m: (0, 0),
        ),
        "roll.platforms": _make_stub_module(
            "roll.platforms", current_platform=SimpleNamespace(device_type="cpu", empty_cache=lambda: None)
        ),
        "roll.third_party": _make_stub_module("roll.third_party"),
        "roll.third_party.megatron": _make_stub_module("roll.third_party.megatron"),
        "roll.third_party.megatron.compile_warmup": _make_stub_module(
            "roll.third_party.megatron.compile_warmup", compile_warmup_pipeline_stages=lambda *a, **kw: None
        ),
        "roll.third_party.megatron.model_update": _make_stub_module(
            "roll.third_party.megatron.model_update", MegatronWeightUpdater=object
        ),
        "roll.third_party.megatron.mtp_patcher": _make_stub_module(
            "roll.third_party.megatron.mtp_patcher", patch_mtp_functions=lambda: None
        ),
        "roll.third_party.megatron.offload_states_patch": _make_stub_module(
            "roll.third_party.megatron.offload_states_patch",
            MegatronOffloadStateType=SimpleNamespace(model_params="m", optimizer_states="o", other_params="x"),
            bind_megatron_offload_states_func=lambda **kw: None,
            checkpoint_grad_buffer_offload=lambda *a, **kw: nullcontext(),
            cleanup_ddp_buffers=lambda *a, **kw: None,
            is_model_params_offloaded=lambda *a, **kw: False,
            offload_megatron_no_grad_module=lambda *a, **kw: None,
            reload_megatron_no_grad_module=lambda *a, **kw: None,
        ),
        "roll.third_party.megatron.optimizer": _make_stub_module(
            "roll.third_party.megatron.optimizer", get_megatron_optimizer=lambda *a, **kw: object()
        ),
        "roll.third_party.megatron.optimizer_config": _make_stub_module(
            "roll.third_party.megatron.optimizer_config", build_optimizer_config=lambda cls, cfg, args: cfg
        ),
        "roll.third_party.megatron.router_replay_utils": _make_stub_module(
            "roll.third_party.megatron.router_replay_utils",
            collect_r2_router_indices=lambda *a, **kw: None,
            finalize_r2_routed_experts=lambda *a, **kw: None,
            set_router_replay_data=lambda *a, **kw: None,
            RouterReplayHelper=object,
        ),
        "roll.third_party.megatron.tensor_parallel": _make_stub_module(
            "roll.third_party.megatron.tensor_parallel", vocab_parallel_entropy=lambda *a, **kw: None
        ),
        "roll.third_party.megatron.util": _make_stub_module(
            "roll.third_party.megatron.util", unwrap_model=lambda m: m
        ),
        "roll.utils": _make_stub_module("roll.utils"),
        "roll.utils.adapter_init": _make_stub_module(
            "roll.utils.adapter_init",
            AdapterInitError=_AdapterInitError,
            _compute_tensor_digest=lambda t: "digest",
            agree_on_errors=_fake_agree_on_errors,
            check_adapter_states=lambda *a, **kw: None,
            read_init_receipt=lambda p: {},
            restore_adapter_states=lambda *a, **kw: None,
            write_init_receipt=lambda *a, **kw: {},
            write_layout=lambda *a, **kw: "sha",
        ),
        "roll.utils.constants": _make_stub_module(
            "roll.utils.constants",
            DIST_OPTIMIZER_DIR="dist_optimizer",
            IGNORE_INDEX=-100,
            OPTIMIZER_NAME="optimizer.pt",
            RNG_STATE_DIR="rng_state",
            SCHEDULER_NAME="scheduler.pt",
        ),
        "roll.utils.context_managers": _make_stub_module(
            "roll.utils.context_managers", disable_gradients=lambda *a, **kw: nullcontext()
        ),
        "roll.utils.dynamic_batching": _make_stub_module(
            "roll.utils.dynamic_batching", make_micro_batch_iter_for_dynamic_batching=lambda b: iter([])
        ),
        "roll.utils.functionals": _make_stub_module(
            "roll.utils.functionals",
            adjust_sequence_length=lambda *a, **kw: None,
            append_to_dict=lambda *a, **kw: None,
            reduce_metrics=lambda m: dict(m),
        ),
        "roll.utils.logging": _make_stub_module("roll.utils.logging", get_logger=lambda: fake_logger),
        "roll.utils.offload_states": _make_stub_module(
            "roll.utils.offload_states",
            OffloadStateType=SimpleNamespace(model_params="m", optimizer_states="o", other_params="x"),
            clear_memory=lambda **kw: None,
        ),
        "roll.utils.sequence_packing": _make_stub_module(
            "roll.utils.sequence_packing",
            make_micro_batch_iter_for_sequence_packing=lambda *a, **kw: iter([]),
            restore_results_order=lambda *a, **kw: None,
        ),
    }
    for name, mod in stubs.items():
        monkeypatch.setitem(sys.modules, name, mod)
    return _load_file_module(
        "_test_r4_megatron_strategy",
        ROLL_ROOT / "roll" / "distributed" / "strategy" / "megatron_strategy.py",
    )


def _load_base_pipeline_module(monkeypatch):
    if _has_real_deps("ray", "transformers", "torch"):
        if str(ROLL_ROOT) not in sys.path:
            sys.path.insert(0, str(ROLL_ROOT))
        return importlib.import_module("roll.pipeline.base_pipeline")

    fake_logger = _FakeLogger()

    class FakeWorkerState:
        def __init__(self, step=-1, log_history=None, kv=None):
            self.step = step
            self.log_history = [] if log_history is None else log_history
            self.kv = {} if kv is None else kv

        @classmethod
        def load_from_json(cls, load_dir: str, tag: str):
            path = os.path.join(load_dir, f"worker_state_{tag}.json")
            with open(path, "r", encoding="utf-8") as fh:
                return cls(**json.loads(fh.read()))

        @staticmethod
        def load_rng_state(load_dir, tag):
            raise AssertionError("load_rng_state must not be called")

    class FakeDataProto:
        @staticmethod
        def materialize_concat(data_refs, timeout=None):
            return SimpleNamespace(meta_info={"metrics": {}})

    class FakeCheckpointManager:
        def __init__(self, checkpoint_config=None, register=False):
            self.checkpoint_config = dict(checkpoint_config or {})
            self.register = register
            self.uploads = []

        def init_register_counter(self, n):
            return None

        def upload(self, ckpt_id, local_state_path):
            self.uploads.append((ckpt_id, local_state_path))

    class FakeResourceManager:
        def __init__(self, *args, **kwargs):
            pass

    stubs = {
        "ray": _make_stub_module("ray", remote=lambda fn: fn),
        "ray.util": _make_stub_module("ray.util"),
        "ray.util.placement_group": _make_stub_module("ray.util.placement_group", PlacementGroup=object),
        "ray.util.scheduling_strategies": _make_stub_module(
            "ray.util.scheduling_strategies", PlacementGroupSchedulingStrategy=object
        ),
        "transformers": _make_stub_module("transformers", set_seed=lambda seed=0: None),
        "roll": _make_stub_module("roll"),
        "roll.distributed": _make_stub_module("roll.distributed"),
        "roll.distributed.executor": _make_stub_module("roll.distributed.executor"),
        "roll.distributed.executor.cluster": _make_stub_module("roll.distributed.executor.cluster", Cluster=object),
        "roll.distributed.executor.model_update_group": _make_stub_module(
            "roll.distributed.executor.model_update_group", ModelUpdateGroup=object
        ),
        "roll.distributed.scheduler": _make_stub_module("roll.distributed.scheduler"),
        "roll.distributed.scheduler.protocol": _make_stub_module(
            "roll.distributed.scheduler.protocol", DataProto=FakeDataProto
        ),
        "roll.distributed.scheduler.resource_manager": _make_stub_module(
            "roll.distributed.scheduler.resource_manager", ResourceManager=FakeResourceManager
        ),
        "roll.distributed.scheduler.transfer_backend": _make_stub_module(
            "roll.distributed.scheduler.transfer_backend", init_transfer_backend=lambda *a, **kw: None
        ),
        "roll.utils": _make_stub_module("roll.utils"),
        "roll.utils.checkpoint_manager": _make_stub_module(
            "roll.utils.checkpoint_manager",
            CheckpointManager=FakeCheckpointManager,
            download_model=lambda p, *a, **kw: p,
            get_latest_ckpt=lambda *a, **kw: None,
        ),
        "roll.utils.functionals": _make_stub_module("roll.utils.functionals", reduce_metrics=lambda m: dict(m)),
        "roll.utils.import_utils": _make_stub_module("roll.utils.import_utils", safe_import_class=lambda *a, **kw: None),
        "roll.utils.logging": _make_stub_module("roll.utils.logging", get_logger=lambda: fake_logger),
        "roll.utils.telemetry": _make_stub_module(
            "roll.utils.telemetry",
            init_telemetry=lambda *a, **kw: None,
            shutdown_telemetry=lambda *a, **kw: None,
            start_otel_collector=lambda *a, **kw: None,
        ),
        "roll.utils.tracking": _make_stub_module(
            "roll.utils.tracking",
            create_tracker=lambda *a, **kw: SimpleNamespace(log=lambda **kw: None),
            inject_gpu_type_info=lambda *a, **kw: None,
        ),
        "roll.utils.worker_state": _make_stub_module("roll.utils.worker_state", WorkerState=FakeWorkerState),
    }
    for name, mod in stubs.items():
        monkeypatch.setitem(sys.modules, name, mod)
    return _load_file_module("_test_r4_base_pipeline", ROLL_ROOT / "roll" / "pipeline" / "base_pipeline.py")


def test_one_optimizer_step_per_rollout_merges_microbatches_and_aligns_set_max_steps(monkeypatch):
    base_cfg_mod = _load_base_config_module(monkeypatch)
    worker_mod = _load_base_worker_module(monkeypatch)
    megatron_mod = _load_megatron_strategy_module(monkeypatch)

    # New opt-in defaults on BaseConfig.
    base_fields = {f.name: f.default for f in dataclasses.fields(base_cfg_mod.BaseConfig)}
    assert base_fields["one_optimizer_step_per_rollout"] is False
    assert base_fields["resume_weights_only_hf"] is False
    assert base_fields["cleanup_checkpoint_root"] is False

    # ActorWorker.train_step merges all 12 microbatches into 1 optimizer step when enabled.
    ga_calls: list[int] = []

    def fake_iter(data, epochs, ga_steps=1):
        ga_calls.append(ga_steps)
        num_mbs = int(data.meta_info["num_micro_batchs"])
        for _ in range(epochs):
            for i in range(0, num_mbs, ga_steps):
                yield SimpleNamespace(meta_info={"num_micro_batchs": min(ga_steps, num_mbs - i)})

    monkeypatch.setattr(worker_mod, "make_mini_batch_iter_for_dynamic_batching", fake_iter)
    if hasattr(worker_mod, "state_offload_manger"):
        monkeypatch.setattr(worker_mod, "state_offload_manger", lambda **kw: nullcontext())
    if hasattr(worker_mod, "current_platform"):
        monkeypatch.setattr(worker_mod, "current_platform", SimpleNamespace(device_type="cpu"))

    def make_worker(one_step: bool, ppo_epochs: int = 1):
        worker = worker_mod.ActorWorker.__new__(worker_mod.ActorWorker)
        worker.worker_name = "actor_train-0"
        worker.cluster_name = "actor_train"
        _attach_fake_logger(worker, _FakeLogger())
        worker._logprobs_cache = {}
        worker.worker_config = SimpleNamespace(
            use_dynamic_batching_in_train=True,
            use_sequence_packing=False,
            training_args=SimpleNamespace(per_device_train_batch_size=1, gradient_accumulation_steps=1),
        )
        worker.pipeline_config = SimpleNamespace(
            ppo_epochs=ppo_epochs,
            seed=42,
            one_optimizer_step_per_rollout=one_step,
        )
        worker.strategy = SimpleNamespace(scheduler=SimpleNamespace(get_last_lr=lambda: [1e-6]))
        step_calls = []

        def fake_run(batch):
            step_calls.append(batch)
            return {"actor/loss@sum": 2.0}

        worker._run_strategy_train_step = fake_run
        return worker, step_calls

    class _DataObj:
        def __init__(self):
            self.batch = SimpleNamespace(batch_size=[12])
            self.meta_info = {"global_step": 0, "num_micro_batchs": 12, "is_offload_states": False}

        def to(self, device):
            return self

    w_on, calls_on = make_worker(one_step=True, ppo_epochs=1)
    out_on = w_on.train_step(_DataObj())
    assert ga_calls[-1] == 12
    assert len(calls_on) == 1
    assert out_on.meta_info["metrics"]["actor/backward_steps"] == 1
    assert out_on.meta_info["metrics"]["actor/loss@sum"] == 2.0

    w_off, calls_off = make_worker(one_step=False, ppo_epochs=1)
    out_off = w_off.train_step(_DataObj())
    assert ga_calls[-1] == 1
    assert len(calls_off) == 12
    assert out_off.meta_info["metrics"]["actor/backward_steps"] == 12

    # PPOConfig.set_max_steps(5) alignment.
    def make_ppo(one_step: bool, ppo_epochs: int = 1, use_dynamic_batching: bool = True):
        return SimpleNamespace(
            max_steps=100,
            rollout_batch_size=20,
            ppo_epochs=ppo_epochs,
            one_optimizer_step_per_rollout=one_step,
            actor_infer=SimpleNamespace(generating_args=SimpleNamespace(num_return_sequences=1)),
            actor_train=SimpleNamespace(
                use_dynamic_batching_in_train=use_dynamic_batching,
                training_args=SimpleNamespace(per_device_train_batch_size=1, gradient_accumulation_steps=1, max_steps=0),
            ),
            critic=SimpleNamespace(
                training_args=SimpleNamespace(per_device_train_batch_size=1, gradient_accumulation_steps=1, max_steps=0)
            ),
        )

    # Fail closed when one_optimizer_step_per_rollout=True and use_dynamic_batching_in_train=False.
    ppo_invalid = make_ppo(one_step=True, ppo_epochs=1, use_dynamic_batching=False)
    with pytest.raises(ValueError, match="use_dynamic_batching_in_train"):
        base_cfg_mod.PPOConfig.set_max_steps(ppo_invalid, 5)

    w_invalid, _ = make_worker(one_step=True, ppo_epochs=1)
    w_invalid.worker_config.use_dynamic_batching_in_train = False
    with pytest.raises(ValueError, match="use_dynamic_batching_in_train"):
        w_invalid.train_step(_DataObj())

    ppo_on = make_ppo(one_step=True, ppo_epochs=1)
    base_cfg_mod.PPOConfig.set_max_steps(ppo_on, 5)
    assert ppo_on.actor_train.training_args.max_steps == 5

    ppo_on_ep2 = make_ppo(one_step=True, ppo_epochs=2)
    base_cfg_mod.PPOConfig.set_max_steps(ppo_on_ep2, 5)
    assert ppo_on_ep2.actor_train.training_args.max_steps == 10

    ppo_off = make_ppo(one_step=False, ppo_epochs=1)
    base_cfg_mod.PPOConfig.set_max_steps(ppo_off, 5)
    assert ppo_off.actor_train.training_args.max_steps == 100

    # MegatronTrainStrategy.initialize must keep max_steps=5 (NOT 5 // 10) when enabled.
    fake_model = SimpleNamespace(
        config=SimpleNamespace(finalize_model_grads_func=None),
        get_models=lambda: [SimpleNamespace(config=SimpleNamespace())],
    )
    monkeypatch.setattr(megatron_mod, "default_tokenizer_provider", lambda **kw: None)
    monkeypatch.setattr(megatron_mod, "default_processor_provider", lambda **kw: None)
    monkeypatch.setattr(megatron_mod, "get_forward_backward_func", lambda: (lambda **kw: []))
    monkeypatch.setattr(megatron_mod, "DistributedDataParallel", lambda **kw: kw["module"])
    monkeypatch.setattr(megatron_mod, "build_optimizer_config", lambda cls, cfg, args: cfg)
    monkeypatch.setattr(megatron_mod, "get_megatron_optimizer", lambda *a, **kw: object())
    monkeypatch.setattr(megatron_mod, "bind_megatron_offload_states_func", lambda **kw: None)
    monkeypatch.setattr(
        megatron_mod,
        "get_megatron_lr_scheduler",
        lambda *a, **kw: SimpleNamespace(get_last_lr=lambda: [1e-6]),
    )
    monkeypatch.setattr(megatron_mod, "build_sharded_state_dict_metadata", lambda *a, **kw: {})
    monkeypatch.setattr(megatron_mod, "clear_memory", lambda **kw: None)
    monkeypatch.setattr(megatron_mod.dist, "barrier", lambda *a, **kw: None)
    monkeypatch.setattr(
        megatron_mod,
        "mpu",
        SimpleNamespace(
            get_data_parallel_rank=lambda: 0,
            get_data_parallel_world_size=lambda: 10,
            get_tensor_model_parallel_rank=lambda: 0,
            get_tensor_model_parallel_world_size=lambda: 1,
            get_pipeline_model_parallel_rank=lambda: 0,
            get_pipeline_model_parallel_world_size=lambda: 1,
            get_context_parallel_world_size=lambda: 1,
            get_context_parallel_rank=lambda: 0,
            get_data_parallel_group=lambda with_context_parallel=False: None,
        ),
    )

    def run_megatron_init(one_step: bool, initial_max_steps: int) -> int:
        strat = megatron_mod.MegatronTrainStrategy.__new__(megatron_mod.MegatronTrainStrategy)
        strat.worker = SimpleNamespace(
            pipeline_config=SimpleNamespace(
                sequence_length=128,
                one_optimizer_step_per_rollout=one_step,
            ),
            rank_info=SimpleNamespace(dp_rank=0, dp_size=10, tp_rank=0, tp_size=1, pp_rank=0, pp_size=1, cp_rank=0, cp_size=1),
        )
        strat.worker_config = SimpleNamespace(
            model_args=SimpleNamespace(),
            training_args=SimpleNamespace(max_steps=initial_max_steps),
            use_dynamic_batching_in_train=True,
            use_sequence_packing=False,
        )
        strat.megatron_train_args = SimpleNamespace(
            optimizer="adam",
            learning_rate=1e-6,
            lr_scheduler_kwargs={},
            weight_decay=0.0,
            adam_beta1=0.9,
            adam_beta2=0.95,
            adam_epsilon=1e-8,
            fp16=False,
            bf16=True,
            accumulate_allreduce_grads_in_fp32=False,
            overlap_grad_reduce=False,
            use_distributed_optimizer=False,
            check_for_nan_in_loss_and_grad=False,
            ddp_bucket_size=None,
            optimizer_cpu_offload=False,
            max_grad_norm=1.0,
            compile_warmup=False,
            max_steps=0,
        )
        strat._configure_bounded_rl_token_statistics = lambda: None
        strat._validate_vlm_packing_support = lambda: None
        strat._rebuild_router_replay_instances = lambda: None
        strat._verify_adapter_init_optimizer_masters = lambda: None
        strat._warmup_p2p_comms = lambda: None
        strat.initialize(model_provider=lambda **kw: fake_model)
        return strat.megatron_train_args.max_steps

    assert run_megatron_init(one_step=True, initial_max_steps=5) == 5
    assert run_megatron_init(one_step=False, initial_max_steps=100) == 10


def test_resume_weights_only_hf_injects_path_before_initialize_verifies_masters_and_skips_load(monkeypatch, tmp_path):
    worker_mod = _load_base_worker_module(monkeypatch)
    megatron_mod = _load_megatron_strategy_module(monkeypatch)
    bp_mod = _load_base_pipeline_module(monkeypatch)
    torch_mod = sys.modules["torch"]

    load_dir = tmp_path / "hf_ckpt"
    load_dir.mkdir()
    (load_dir / "model.safetensors").write_bytes(b"safetensors")

    seen: dict[str, Any] = {"init_path": None, "load_called": False, "verify_called": False}

    class FakeStrategy:
        tokenizer = object()

        def __init__(self, worker):
            self.worker = worker

        def initialize(self, model_provider):
            seen["init_path"] = self.worker.worker_config.model_args.model_name_or_path

        def load_checkpoint(self, load_dir, tag="checkpoint"):
            seen["load_called"] = True

        def verify_full_weights_match_masters(self):
            seen["verify_called"] = True
            return 2

        def offload_states(self):
            pass

    monkeypatch.setattr(worker_mod, "create_strategy", lambda worker: FakeStrategy(worker))
    monkeypatch.setattr(worker_mod, "download_model", lambda p, *a, **kw: p)
    monkeypatch.setattr(bp_mod, "download_model", lambda p, *a, **kw: p)
    monkeypatch.setattr(bp_mod, "init_transfer_backend", lambda *a, **kw: None)
    monkeypatch.setattr(bp_mod, "create_tracker", lambda *a, **kw: SimpleNamespace(log=lambda **kw: None))
    monkeypatch.setattr(bp_mod, "set_seed", lambda seed=0: None)

    def make_actor_worker(pipe_cfg, lora_target=None):
        wc = SimpleNamespace(
            model_args=SimpleNamespace(model_name_or_path="/orig/base", model_type=None, lora_target=lora_target)
        )
        w = worker_mod.ActorWorker.__new__(worker_mod.ActorWorker)
        w.worker_config = wc
        w.worker_name = "actor_train-0"
        w.cluster_name = "actor_train"
        w.local_rank = 0
        _attach_fake_logger(w, _FakeLogger())
        w._inflight_upload_lock = threading.Lock()
        w._inflight_upload_steps = {}
        w._logprobs_cache = {}
        w.pipeline_config = None
        w.strategy = None
        return w

    pipe_cfg = SimpleNamespace(
        resume_from_checkpoint=str(load_dir),
        auto_resume=False,
        resume_weights_only_hf=True,
        use_critic=False,
        checkpoint_config={},
    )
    w = make_actor_worker(pipe_cfg)
    w.initialize(pipe_cfg)
    assert seen["init_path"] == str(load_dir)
    assert seen["load_called"] is False
    assert seen["verify_called"] is True

    # Fail-closed checks: unresolved checkpoint raises ValueError before strategy init.
    monkeypatch.setattr(worker_mod, "get_latest_ckpt", lambda cfg: None)
    for label, resume_val, auto_resume in [
        ("none_configured", False, False),
        ("auto_resume_empty", False, True),
        ("resume_true_empty", True, False),
    ]:
        missing_cfg = SimpleNamespace(
            resume_from_checkpoint=resume_val,
            auto_resume=auto_resume,
            resume_weights_only_hf=True,
            use_critic=False,
            checkpoint_config={},
        )
        seen["init_path"] = None
        missing_worker = make_actor_worker(missing_cfg)
        with pytest.raises(ValueError, match="resume_weights_only_hf"):
            missing_worker.initialize(missing_cfg)
        assert seen["init_path"] is None

    # Fail-closed checks.
    for label, cfg_kwargs, lora_target, extra_file in [
        ("use_critic", {"use_critic": True}, None, None),
        ("lora_target", {}, ["q_proj"], None),
        ("adapter_config", {}, None, "adapter_config.json"),
        ("adapter_layout", {}, None, "adapter_layout.json"),
        ("nested_adapter_config", {}, None, "nested/sub/adapter_config.json"),
        ("nested_adapter_layout", {}, None, "nested/adapter_layout.json"),
        ("nested_adapter_safetensors", {}, None, "nested/adapter_model.safetensors"),
        ("nested_adapter_bin", {}, None, "nested/adapter_model.bin"),
        ("no_safetensors", {}, None, "EMPTY"),
    ]:
        bad_dir = tmp_path / f"bad_{label}"
        bad_dir.mkdir()
        if extra_file != "EMPTY":
            (bad_dir / "model.safetensors").write_bytes(b"safetensors")
        if extra_file and extra_file != "EMPTY":
            target_file = bad_dir / extra_file
            target_file.parent.mkdir(parents=True, exist_ok=True)
            target_file.write_text("{}", encoding="utf-8")
        bad_cfg = SimpleNamespace(
            resume_from_checkpoint=str(bad_dir),
            auto_resume=False,
            resume_weights_only_hf=True,
            use_critic=cfg_kwargs.get("use_critic", False),
            checkpoint_config={},
        )
        seen["init_path"] = None
        bad_worker = make_actor_worker(bad_cfg, lora_target=lora_target)
        with pytest.raises(RuntimeError):
            bad_worker.initialize(bad_cfg)
        assert seen["init_path"] is None

    # verify_full_weights_match_masters on ChainedOptimizer with 2 sub-optimizers (bf16 + fp32 shard slices).
    def make_param(vals, dtype):
        return torch_mod.tensor(vals, dtype=dtype)

    p1 = make_param([1.0, 2.0, 3.0, 4.0], torch_mod.bfloat16)
    p2 = make_param([0.5, -1.5, 2.5, -3.5], torch_mod.float32)
    s1 = p1.detach().view(-1)[1:3]
    m1_ok = torch_mod.tensor([2.001, 3.0], dtype=torch_mod.float32)  # within bf16 rounding tolerance of 2.0
    s2 = p2.detach().view(-1)[0:2]
    m2_ok = torch_mod.tensor([0.5, -1.5], dtype=torch_mod.float32)

    sub_opt_1 = SimpleNamespace(
        model_float16_groups=[[p1]],
        shard_float16_groups=[[s1]],
        shard_fp32_from_float16_groups=[[m1_ok]],
    )
    sub_opt_2 = SimpleNamespace(
        model_fp32_groups=[[p2]],
        shard_fp32_groups=[[s2]],
        gpu_params_map_cpu_copy={s2: m2_ok},
    )
    chained_ok = SimpleNamespace(chained_optimizers=[sub_opt_1, sub_opt_2])

    class _FakeModelChunk:
        def __init__(self, named):
            self._named = named

        def named_parameters(self):
            return list(self._named)

    strat = megatron_mod.MegatronTrainStrategy.__new__(megatron_mod.MegatronTrainStrategy)
    strat.models_unwrapped = [_FakeModelChunk([("layer0.w", p1), ("layer1.w", p2)])]
    strat.optimizer = chained_ok
    assert strat.verify_full_weights_match_masters() == 2

    # Corrupted master in second sub-optimizer must raise.
    m2_bad = torch_mod.tensor([0.5, -9.0], dtype=torch_mod.float32)
    sub_opt_2_bad = SimpleNamespace(
        model_fp32_groups=[[p2]],
        shard_fp32_groups=[[s2]],
        gpu_params_map_cpu_copy={s2: m2_bad},
    )
    strat.optimizer = SimpleNamespace(chained_optimizers=[sub_opt_1, sub_opt_2_bad])
    with pytest.raises(RuntimeError, match="master"):
        strat.verify_full_weights_match_masters()

    # Cross-rank error sync via agree_on_errors when dist is initialized.
    def fake_all_gather(out, obj):
        out[0] = obj
        out[1] = "RuntimeError: rank 1 master mismatch"

    monkeypatch.setattr(megatron_mod.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(megatron_mod.dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(megatron_mod.dist, "all_gather_object", fake_all_gather)
    strat.optimizer = chained_ok
    with pytest.raises(RuntimeError, match="rank 1"):
        strat.verify_full_weights_match_masters()

    # CpuMasterWeightProvider-style leaf (separate shard object + opt_group_ranges/gbuf_ranges).
    monkeypatch.setattr(megatron_mod.dist, "is_initialized", lambda: False)
    p3 = make_param([1.0, 2.0, 4.0, 8.0], torch_mod.bfloat16)
    detached_shard = make_param([2.0, 4.0], torch_mod.bfloat16)
    cpu_master = torch_mod.tensor([2.0, 4.0], dtype=torch_mod.float32)
    cpu_leaf = SimpleNamespace(
        config=SimpleNamespace(offload_model_from_cpu_master=True),
        opt_group_ranges=[{"params": [p3]}],
        shard_float16_groups=[[detached_shard]],
        shard_fp32_groups=[[]],
        model_param_gbuf_map={p3: ("buf0", torch_mod.bfloat16, 0)},
        gbuf_ranges={"buf0": {torch_mod.bfloat16: {0: {"param_map": {p3: {"param": SimpleNamespace(start=1, end=3)}}}}}},
        optimizer=SimpleNamespace(
            param_groups=[{"params": [detached_shard]}],
            param_to_fp32_param={detached_shard: cpu_master},
            gpu_params_map_cpu_copy={detached_shard: cpu_master},
        ),
    )
    strat.models_unwrapped = [_FakeModelChunk([("layer2.w", p3)])]
    strat.optimizer = SimpleNamespace(chained_optimizers=[cpu_leaf])
    assert strat.verify_full_weights_match_masters() == 1

    # BasePipeline.__init__ restores step and log_history only when resume_weights_only_hf=True.
    pipe_ckpt = tmp_path / "pipe_resume"
    (pipe_ckpt / "pipeline").mkdir(parents=True)
    (pipe_ckpt / "pipeline" / "worker_state_pipeline.json").write_text(
        json.dumps({"step": 7, "log_history": [{"system/step": 7}], "kv": {"should_ignore": 1}}),
        encoding="utf-8",
    )
    bp_cfg = SimpleNamespace(
        seed=42,
        num_nodes=1,
        num_gpus_per_node=1,
        strict_node_placement=False,
        checkpoint_config={},
        track_with="stdout",
        tracker_kwargs={},
        exp_name="exp",
        transfer_backend=None,
        resume_from_checkpoint=str(pipe_ckpt),
        auto_resume=False,
        resume_weights_only_hf=True,
        to_dict=lambda: {},
    )
    pipe = bp_mod.BasePipeline(bp_cfg)
    assert pipe.state.step == 7
    assert pipe.state.log_history == [{"system/step": 7}]
    assert pipe.state.kv == {}
    pipe.executor.shutdown(wait=True)


def test_hf_publish_marker_and_cleanup_respects_real_rise_pins_and_inflight_uploads(monkeypatch, tmp_path):
    worker_mod = _load_base_worker_module(monkeypatch)
    bp_mod = _load_base_pipeline_module(monkeypatch)

    work_root = tmp_path / "work_root"
    ckpt_root = work_root / "exports" / "ckpt_root"
    output_dir = tmp_path / "out"
    pins_dir = work_root / ".pins"
    ckpt_root.mkdir(parents=True)
    output_dir.mkdir(parents=True)
    monkeypatch.setenv("RISE_WORK_ROOT", str(work_root))

    for step in (0, 1, 2, 3):
        (ckpt_root / f"checkpoint-{step}").mkdir()
        (output_dir / "actor_train-0" / f"checkpoint-{step}").mkdir(parents=True)
        (output_dir / "pipeline" / f"checkpoint-{step}").mkdir(parents=True)

    # Active Rise pin for checkpoint-1; expired pin for checkpoint-0 must NOT block deletion.
    pin_1 = pins_dir / "exports__checkpoint-1"
    pin_1.mkdir(parents=True)
    (pin_1 / "tok-live").write_text(json.dumps({"expires_at": time.time() + 3600.0}), encoding="utf-8")

    pin_0_expired = pins_dir / "exports__checkpoint-0"
    pin_0_expired.mkdir(parents=True)
    (pin_0_expired / "tok-expired").write_text(json.dumps({"expires_at": time.time() - 10.0}), encoding="utf-8")

    # Worker mark_hf_published writes atomically only on local_rank == 0.
    def make_worker(local_rank: int):
        w = worker_mod.ActorWorker.__new__(worker_mod.ActorWorker)
        w.local_rank = local_rank
        w.worker_name = f"actor_train-{local_rank}"
        w.cluster_name = "actor_train"
        _attach_fake_logger(w, _FakeLogger())
        w._inflight_upload_lock = threading.Lock()
        w._inflight_upload_steps = {}
        w.pipeline_config = SimpleNamespace(
            output_dir=str(output_dir),
            checkpoint_config={"output_dir": str(ckpt_root)},
            cleanup_checkpoint_root=True,
        )
        w.worker_config = SimpleNamespace(
            training_args=SimpleNamespace(save_hf_model=True),
            strategy_args=SimpleNamespace(strategy_config={"save_only_model": True}),
        )
        return w

    w_rank1 = make_worker(local_rank=1)
    w_rank1.mark_hf_published("checkpoint-0")
    assert not (ckpt_root / "checkpoint-0" / ".rise_hf_published.json").exists()

    w_rank0 = make_worker(local_rank=0)
    for step in (0, 1, 3):
        w_rank0.mark_hf_published(f"checkpoint-{step}")
    marker_path = ckpt_root / "checkpoint-0" / ".rise_hf_published.json"
    assert marker_path.is_file()
    payload = json.loads(marker_path.read_text(encoding="utf-8"))
    assert payload["ckpt_id"] == "checkpoint-0"

    # checkpoint-2 has an in-flight worker upload future.
    pending_fut = concurrent.futures.Future()
    w_rank1.track_upload_future(2, pending_fut)
    assert 2 in w_rank1._inflight_upload_steps

    # Also test driver-side cleanup_checkpoint_root=False leaves ckpt_root untouched.
    pipe = bp_mod.BasePipeline.__new__(bp_mod.BasePipeline)
    pipe.pipeline_config = SimpleNamespace(
        max_ckpt_to_keep=1,
        output_dir=str(output_dir),
        checkpoint_config={"output_dir": str(ckpt_root)},
        cleanup_checkpoint_root=False,
    )
    pipe._inflight_upload_steps = {}
    pipe._cleanup_old_checkpoints()
    assert (ckpt_root / "checkpoint-0").exists()

    # Recreate output_dir/actor_train-0/checkpoint-0 for the cleanup_checkpoint_root=True test.
    (output_dir / "actor_train-0" / "checkpoint-0").mkdir(parents=True, exist_ok=True)
    (output_dir / "pipeline" / "checkpoint-0").mkdir(parents=True, exist_ok=True)

    # Also mark checkpoint-2 published so only in-flight protects it.
    w_rank0.mark_hf_published("checkpoint-2")

    pipe.pipeline_config.cleanup_checkpoint_root = True
    pipe.actor_train = SimpleNamespace(
        worker_config=w_rank0.worker_config,
        get_inflight_upload_steps=lambda: [w_rank0.get_inflight_upload_steps(), w_rank1.get_inflight_upload_steps()],
        cleanup_old_checkpoints=lambda steps_to_delete: [
            w_rank0.cleanup_old_checkpoints(steps_to_delete),
            w_rank1.cleanup_old_checkpoints(steps_to_delete),
        ],
    )
    pipe._cleanup_old_checkpoints()

    assert not (ckpt_root / "checkpoint-0").exists()
    assert not (output_dir / "actor_train-0" / "checkpoint-0").exists()
    assert not (output_dir / "pipeline" / "checkpoint-0").exists()
    assert (ckpt_root / "checkpoint-1").exists()
    assert (ckpt_root / "checkpoint-2").exists()
    assert (ckpt_root / "checkpoint-3").exists()

    pending_fut.set_result(None)

    # Unpublished checkpoint-4 must NOT be deleted in HF-only mode.
    (ckpt_root / "checkpoint-4").mkdir()
    (ckpt_root / "checkpoint-5").mkdir()
    w_rank0.mark_hf_published("checkpoint-5")
    res = w_rank0.cleanup_old_checkpoints([4])
    assert (ckpt_root / "checkpoint-4").exists()
    assert 4 in res["skipped"]

    # MegatronTrainStrategy.save_checkpoint HF-only branch must still call upload on every rank
    # and track async upload futures on worker._inflight_upload_steps.
    megatron_mod = _load_megatron_strategy_module(monkeypatch)
    monkeypatch.setattr(megatron_mod.dist, "get_rank", lambda *a, **kw: 0)
    monkeypatch.setattr(megatron_mod.dist, "is_initialized", lambda: False)
    monkeypatch.setattr(megatron_mod, "clear_memory", lambda **kw: None)
    upload_calls = []
    submitted_fut = concurrent.futures.Future()
    strat = megatron_mod.MegatronTrainStrategy.__new__(megatron_mod.MegatronTrainStrategy)
    strat.load_states = lambda *a, **kw: None
    strat.model = SimpleNamespace(save_pretrained_as_hf=lambda save_dir: None)
    strat.tokenizer = None
    strat.processor = None
    strat.megatron_train_args = SimpleNamespace(save_hf_model=True, save_only_model=True, ckpt_format="torch_dist")
    strat.worker_config = SimpleNamespace(checkpoint_config={"async_upload": True})
    strat.worker = w_rank1
    strat.thread_executor = SimpleNamespace(
        submit=lambda fn, **kw: (upload_calls.append((fn, kw)), submitted_fut)[1]
    )
    strat.checkpoint_manager = SimpleNamespace(upload=lambda ckpt_id, local_state_path: None)
    strat.save_checkpoint(save_dir=str(output_dir / "stage"), global_step=7, ckpt_id="checkpoint-7", is_last_step=False)
    assert len(upload_calls) == 1
    assert upload_calls[0][1]["ckpt_id"] == "checkpoint-7"
    assert 7 in w_rank1.get_inflight_upload_steps()
    submitted_fut.set_result(None)
    assert 7 not in w_rank1.get_inflight_upload_steps()

    # Override precedence: strategy_config overrides training_args even when False.
    override_cfg = SimpleNamespace(
        training_args=SimpleNamespace(save_hf_model=True, save_only_model=True),
        strategy_args=SimpleNamespace(strategy_config={"save_hf_model": False}),
    )
    assert worker_mod._is_hf_only_config(None, override_cfg) is False
    pipe.actor_train = SimpleNamespace(worker_config=override_cfg)
    assert pipe._is_hf_only_checkpoint() is False
    override_only_cfg = SimpleNamespace(
        training_args=SimpleNamespace(save_hf_model=True, save_only_model=True),
        strategy_args=SimpleNamespace(strategy_config={"save_only_model": False}),
    )
    assert worker_mod._is_hf_only_config(None, override_only_cfg) is False
    pipe.actor_train = SimpleNamespace(worker_config=override_only_cfg)
    assert pipe._is_hf_only_checkpoint() is False

    # BasePipeline._cleanup_old_checkpoints must NOT bypass marker guard when ckpt_root/checkpoint-<step> is missing.
    assert not (ckpt_root / "checkpoint-0").exists()
    (output_dir / "pipeline" / "checkpoint-0").mkdir(parents=True, exist_ok=True)
    pipe.pipeline_config.cleanup_checkpoint_root = True
    pipe.actor_train = SimpleNamespace(
        worker_config=w_rank0.worker_config,
        get_inflight_upload_steps=lambda: [],
        cleanup_old_checkpoints=lambda steps_to_delete: [w_rank0.cleanup_old_checkpoints(steps_to_delete)],
    )
    pipe._cleanup_old_checkpoints()
    assert (output_dir / "pipeline" / "checkpoint-0").exists()

    # BasePipeline.do_checkpoint waits for async worker uploads before mark_hf_published
    # and never writes .rise_hf_published.json if a worker upload fails.
    monkeypatch.setattr(
        bp_mod.DataProto,
        "materialize_concat",
        staticmethod(lambda data_refs, timeout=None: SimpleNamespace(meta_info={"metrics": {}})),
    )
    def _make_do_ckpt_pipeline(worker_obj, ckpt_dir: Path, out_dir: Path):
        p = bp_mod.BasePipeline.__new__(bp_mod.BasePipeline)
        p.pipeline_config = SimpleNamespace(
            max_steps=10,
            save_steps=1,
            max_ckpt_to_keep=0,
            output_dir=str(out_dir),
            checkpoint_config={"output_dir": str(ckpt_dir), "async_upload": True},
            cleanup_checkpoint_root=True,
        )
        p.state = SimpleNamespace(
            log_history=[{}],
            save_to_json=lambda save_dir, tag: None,
            save_rng_state=lambda save_dir, tag: None,
        )
        p.checkpoint_clusters = [
            SimpleNamespace(world_size=1, do_checkpoint=lambda global_step, is_last_step, blocking: ["ref"])
        ]
        p.checkpoint_manager = SimpleNamespace(
            init_register_counter=lambda n: None,
            upload=lambda ckpt_id, local_state_path: None,
        )
        p.executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        p.resume_futures = []
        p._inflight_upload_steps = {}
        p.actor_train = SimpleNamespace(
            worker_config=worker_obj.worker_config,
            wait_for_upload=lambda step: worker_obj.wait_for_upload(step),
            mark_hf_published=lambda ckpt_id: worker_obj.mark_hf_published(ckpt_id),
            get_inflight_upload_steps=lambda: [worker_obj.get_inflight_upload_steps()],
            cleanup_old_checkpoints=lambda steps_to_delete: [worker_obj.cleanup_old_checkpoints(steps_to_delete)],
        )
        return p

    # Case A: in-flight worker upload -> marker must NOT exist until future finishes.
    w_wait = make_worker(local_rank=0)
    w_wait._failed_upload_errors = {}
    inflight_8 = concurrent.futures.Future()
    w_wait.track_upload_future(8, inflight_8)
    p_wait = _make_do_ckpt_pipeline(w_wait, ckpt_root, output_dir)
    ckpt8_marker = ckpt_root / "checkpoint-8" / ".rise_hf_published.json"
    errors_bg: list[BaseException] = []

    def _run_ckpt_8():
        try:
            p_wait.do_checkpoint(global_step=8, is_last_step=False)
        except BaseException as exc:
            errors_bg.append(exc)

    t = threading.Thread(target=_run_ckpt_8)
    t.start()
    time.sleep(0.05)
    assert not ckpt8_marker.exists()
    assert t.is_alive()
    inflight_8.set_result(None)
    t.join(timeout=5.0)
    assert not t.is_alive()
    assert not errors_bg
    assert ckpt8_marker.is_file()
    p_wait.executor.shutdown(wait=True)

    # Case B: failed worker upload (already pruned by callback!) -> do_checkpoint raises, marker NOT written.
    w_fail = make_worker(local_rank=0)
    w_fail._failed_upload_errors = {}
    failed_9 = concurrent.futures.Future()
    w_fail.track_upload_future(9, failed_9)
    failed_9.set_exception(OSError("disk full"))
    assert 9 not in w_fail.get_inflight_upload_steps()
    p_fail = _make_do_ckpt_pipeline(w_fail, ckpt_root, output_dir)
    with pytest.raises(RuntimeError, match="disk full"):
        p_fail.do_checkpoint(global_step=9, is_last_step=False)
    assert not (ckpt_root / "checkpoint-9" / ".rise_hf_published.json").exists()
    p_fail.executor.shutdown(wait=True)


def test_omegaconf_to_dacite_agentic_config_accepts_all_new_r1_r4_fields(monkeypatch, tmp_path):
    r1_r4_values = {
        "strict_node_placement": True,
        "one_optimizer_step_per_rollout": True,
        "resume_weights_only_hf": True,
        "cleanup_checkpoint_root": True,
        "router_args": {
            "router_name": "EnvAffinityRouter",
            "router_control_slots": 64,
            "prefer_local_node": True,
        },
        "train_env_manager": {
            "group_placement_mode": "group_round_robin",
            "num_worker_nodes": 4,
            "proxy_host": "127.0.0.1",
            "pin_workers_to_nodes": True,
            "num_env_groups": 4,
            "group_size": 1,
            "tags": ["FrozenLake"],
            "num_groups_partition": [4],
        },
    }

    if _has_real_deps("omegaconf", "dacite", "torch", "ray", "transformers"):
        import dacite
        from omegaconf import OmegaConf

        if str(ROLL_ROOT) not in sys.path:
            sys.path.insert(0, str(ROLL_ROOT))
        from roll.pipeline.agentic.agentic_config import AgenticConfig

        cfg_dict = {
            "exp_name": "test_r1_r4",
            "sequence_length": 512,
            "pretrain": "dummy/model",
            "output_dir": str(tmp_path / "output"),
            "logging_dir": str(tmp_path / "logs"),
            "profiler_output_dir": str(tmp_path / "profiler"),
            "length_profiler_dir": str(tmp_path / "len_profiler"),
            "track_with": "stdout",
            "rollout_batch_size": 4,
            "val_batch_size": 4,
            "max_steps": 1,
            "custom_envs": {"FrozenLake": {"env_type": "frozen_lake"}},
            "val_env_manager": {
                "num_env_groups": 4,
                "group_size": 1,
                "tags": ["FrozenLake"],
                "num_groups_partition": [4],
            },
            "actor_infer": {
                "generating_args": {"max_new_tokens": 16},
                "strategy_args": {"strategy_name": "vllm", "strategy_config": {}},
            },
            **r1_r4_values,
        }
        resolved = OmegaConf.to_container(OmegaConf.create(cfg_dict), resolve=True)
        cfg = dacite.from_dict(
            data_class=AgenticConfig,
            data=resolved,
            config=dacite.Config(check_types=False),
        )
        assert cfg.strict_node_placement is True
        assert cfg.one_optimizer_step_per_rollout is True
        assert cfg.resume_weights_only_hf is True
        assert cfg.cleanup_checkpoint_root is True
        assert cfg.router_args.router_control_slots == 64
        assert cfg.router_args.prefer_local_node is True
        assert cfg.train_env_manager.group_placement_mode == "group_round_robin"
        assert cfg.train_env_manager.num_worker_nodes == 4
        assert cfg.train_env_manager.proxy_host == "127.0.0.1"
        assert cfg.train_env_manager.pin_workers_to_nodes is True
        return

    # Fallback when omegaconf/dacite/torch/ray are absent (macOS .venv):
    # load the real base_config.py and agentic_config.py dataclasses with minimal stubs.
    base_cfg_mod = _load_base_config_module(monkeypatch)
    monkeypatch.setitem(sys.modules, "roll.configs.base_config", base_cfg_mod)
    monkeypatch.setitem(
        sys.modules,
        "omegaconf",
        _make_stub_module("omegaconf", DictConfig=dict),
    )
    monkeypatch.setitem(
        sys.modules,
        "roll.pipeline",
        _make_stub_module("roll.pipeline"),
    )
    monkeypatch.setitem(
        sys.modules,
        "roll.pipeline.agentic",
        _make_stub_module("roll.pipeline.agentic"),
    )
    monkeypatch.setitem(
        sys.modules,
        "roll.pipeline.agentic.env_manager",
        _make_stub_module("roll.pipeline.agentic.env_manager"),
    )
    monkeypatch.setitem(
        sys.modules,
        "roll.pipeline.agentic.env_manager.token_mask_utils",
        _make_stub_module("roll.pipeline.agentic.env_manager.token_mask_utils"),
    )
    monkeypatch.setitem(
        sys.modules,
        "roll.utils.constants",
        _make_stub_module("roll.utils.constants", GenerateStopReason=object),
    )
    agentic_cfg_mod = _load_file_module(
        "_test_r4_agentic_config",
        ROLL_ROOT / "roll" / "pipeline" / "agentic" / "agentic_config.py",
    )

    base_fields = {f.name: f.default for f in dataclasses.fields(base_cfg_mod.BaseConfig)}
    router_fields = {f.name: f.default for f in dataclasses.fields(base_cfg_mod.RouterArguments)}
    env_fields = {f.name: f.default for f in dataclasses.fields(agentic_cfg_mod.EnvManagerConfig)}
    agentic_fields = {f.name for f in dataclasses.fields(agentic_cfg_mod.AgenticConfig)}

    for name in (
        "strict_node_placement",
        "one_optimizer_step_per_rollout",
        "resume_weights_only_hf",
        "cleanup_checkpoint_root",
    ):
        assert name in agentic_fields
        assert base_fields[name] is False

    assert router_fields["router_control_slots"] == 0
    assert router_fields["prefer_local_node"] is False
    assert env_fields["group_placement_mode"] == "contiguous"
    assert env_fields["num_worker_nodes"] is None
    assert env_fields["proxy_host"] == "0.0.0.0"
    assert env_fields["pin_workers_to_nodes"] is False

    router = base_cfg_mod.RouterArguments(**r1_r4_values["router_args"])
    env_mgr = agentic_cfg_mod.EnvManagerConfig(**r1_r4_values["train_env_manager"])
    assert router.router_control_slots == 64
    assert router.prefer_local_node is True
    assert env_mgr.group_placement_mode == "group_round_robin"
    assert env_mgr.num_worker_nodes == 4
    assert env_mgr.proxy_host == "127.0.0.1"
    assert env_mgr.pin_workers_to_nodes is True


def test_per_node_rank_zero_guard_and_clear_cache_false(monkeypatch, tmp_path):
    import ast

    worker_mod = _load_base_worker_module(monkeypatch)
    ckpt_root = tmp_path / "ckpt_root"
    output_dir = tmp_path / "out"
    ckpt_root.mkdir()
    output_dir.mkdir()
    (ckpt_root / "checkpoint-1").mkdir()

    def _make_worker(global_rank: int, num_gpus_per_node: int = 4, include_rank_info: bool = True):
        w = worker_mod.ActorWorker.__new__(worker_mod.ActorWorker)
        w.local_rank = 0  # Every 1-GPU Ray actor has LOCAL_RANK=0.
        w.worker_name = f"actor_train-{global_rank}"
        w.cluster_name = "actor_train"
        _attach_fake_logger(w, _FakeLogger())
        w._inflight_upload_lock = threading.Lock()
        w._inflight_upload_steps = {}
        w.rank_info = SimpleNamespace(rank=global_rank) if include_rank_info else None
        w.pipeline_config = SimpleNamespace(
            output_dir=str(output_dir),
            num_gpus_per_node=num_gpus_per_node,
            checkpoint_config={"output_dir": str(ckpt_root)},
            cleanup_checkpoint_root=True,
        )
        w.worker_config = SimpleNamespace(
            training_args=SimpleNamespace(save_hf_model=True),
            strategy_args=SimpleNamespace(strategy_config={"save_only_model": True}),
        )
        return w

    # Case 1: ROLL_NODE_LOCAL_RANK env var takes precedence even when local_rank == 0 on all actors.
    monkeypatch.setenv("ROLL_NODE_LOCAL_RANK", "2")
    w_non_zero = _make_worker(global_rank=0, num_gpus_per_node=4)
    assert w_non_zero._is_node_local_rank_zero() is False
    assert w_non_zero.mark_hf_published("checkpoint-1") is None
    assert not (ckpt_root / "checkpoint-1" / ".rise_hf_published.json").exists()
    assert w_non_zero.cleanup_old_checkpoints([1]) == {"deleted": [], "skipped": []}
    assert (ckpt_root / "checkpoint-1").exists()

    monkeypatch.setenv("ROLL_NODE_LOCAL_RANK", "0")
    w_zero = _make_worker(global_rank=2, num_gpus_per_node=4)
    assert w_zero._is_node_local_rank_zero() is True
    assert w_zero.mark_hf_published("checkpoint-1") is not None
    assert (ckpt_root / "checkpoint-1" / ".rise_hf_published.json").is_file()

    # Case 2: No ROLL_NODE_LOCAL_RANK env var -> rank_info.rank % num_gpus_per_node == 0.
    monkeypatch.delenv("ROLL_NODE_LOCAL_RANK", raising=False)
    workers = [_make_worker(global_rank=r, num_gpus_per_node=4) for r in range(8)]
    writers = [r for r, w in enumerate(workers) if w._is_node_local_rank_zero()]
    assert writers == [0, 4]
    (ckpt_root / "checkpoint-2").mkdir()
    for w in workers:
        if w.rank_info.rank in (1, 2, 3, 5, 6, 7):
            assert w.mark_hf_published("checkpoint-2") is None
            assert w.cleanup_old_checkpoints([1]) == {"deleted": [], "skipped": []}
    assert not (ckpt_root / "checkpoint-2" / ".rise_hf_published.json").exists()
    assert (ckpt_root / "checkpoint-1").exists()

    assert workers[0].mark_hf_published("checkpoint-2") is not None
    assert (ckpt_root / "checkpoint-2" / ".rise_hf_published.json").is_file()
    assert workers[4].cleanup_old_checkpoints([1]) == {"deleted": [1], "skipped": []}
    assert not (ckpt_root / "checkpoint-1").exists()

    # Case 3: No ROLL_NODE_LOCAL_RANK and no rank_info -> fallback to local_rank == 0.
    w_mock_0 = _make_worker(global_rank=0, include_rank_info=False)
    w_mock_1 = _make_worker(global_rank=0, include_rank_info=False)
    w_mock_1.local_rank = 1
    assert w_mock_0._is_node_local_rank_zero() is True
    assert w_mock_1._is_node_local_rank_zero() is False

    # Verify @register(..., clear_cache=False) on all 3 RPCs in base_worker.py.
    source = (ROLL_ROOT / "roll" / "pipeline" / "base_worker.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    found = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "ActorWorker":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name in {
                    "get_inflight_upload_steps",
                    "mark_hf_published",
                    "cleanup_old_checkpoints",
                }:
                    for dec in item.decorator_list:
                        if isinstance(dec, ast.Call) and isinstance(dec.func, ast.Name) and dec.func.id == "register":
                            kw_map = {kw.arg: kw.value for kw in dec.keywords if kw.arg}
                            clear_node = kw_map.get("clear_cache")
                            found[item.name] = (
                                isinstance(clear_node, ast.Constant) and clear_node.value is False
                            )
    assert found == {
        "get_inflight_upload_steps": True,
        "mark_hf_published": True,
        "cleanup_old_checkpoints": True,
    }


def test_actor_worker_initialize_reference_skips_weights_only_hf_and_master_check(monkeypatch, tmp_path):
    worker_mod = _load_base_worker_module(monkeypatch)

    ckpt_dir = tmp_path / "hf_ckpt"
    ckpt_dir.mkdir()
    (ckpt_dir / "model.safetensors").write_bytes(b"safetensors")

    ckpt_downloads: list[str] = []
    base_downloads: list[str] = []
    validate_calls: list[tuple[str, Any, Any]] = []
    orig_validate = worker_mod._validate_resume_weights_only_hf

    def _spy_worker_download(path, *args, **kwargs):
        ckpt_downloads.append(path)
        return path

    def _spy_base_download(path, *args, **kwargs):
        base_downloads.append(path)
        return path

    def _spy_validate(load_dir, pipeline_config, worker_config):
        validate_calls.append((load_dir, pipeline_config, worker_config))
        return orig_validate(load_dir, pipeline_config, worker_config)

    monkeypatch.setattr(worker_mod, "download_model", _spy_worker_download)
    monkeypatch.setattr(sys.modules["roll.utils.checkpoint_manager"], "download_model", _spy_base_download)
    monkeypatch.setattr(worker_mod, "_validate_resume_weights_only_hf", _spy_validate)

    seen: dict[str, Any] = {}

    class FakeStrategy:
        tokenizer = object()

        def __init__(self, worker):
            self.worker = worker

        def initialize(self, model_provider):
            seen["init_path"] = self.worker.worker_config.model_args.model_name_or_path

        def load_checkpoint(self, load_dir, tag="checkpoint"):
            seen["load_called"] = True

        def verify_full_weights_match_masters(self):
            seen["verify_called"] = True
            return 1

        def offload_states(self):
            seen["offload_called"] = True

    monkeypatch.setattr(worker_mod, "create_strategy", lambda worker: FakeStrategy(worker))

    def _make_worker(worker_cfg, worker_name: str, cluster_name: str):
        w = worker_mod.ActorWorker.__new__(worker_mod.ActorWorker)
        w.worker_config = worker_cfg
        w.worker_name = worker_name
        w.cluster_name = cluster_name
        w.local_rank = 0
        logger = _FakeLogger()
        _attach_fake_logger(w, logger)
        w._inflight_upload_lock = threading.Lock()
        w._inflight_upload_steps = {}
        w._logprobs_cache = {}
        w.pipeline_config = None
        w.strategy = None
        return w, logger

    def _reset_spies():
        ckpt_downloads.clear()
        base_downloads.clear()
        validate_calls.clear()
        seen.clear()
        seen.update({"init_path": None, "load_called": False, "verify_called": False, "offload_called": False})

    actor_cfg = SimpleNamespace(
        name="actor_train",
        model_args=SimpleNamespace(model_name_or_path="/orig/pretrain", model_type=None, lora_target=None),
        strategy_args=SimpleNamespace(strategy_name="megatron_train"),
    )
    ref_cfg = SimpleNamespace(
        name="reference",
        model_args=SimpleNamespace(model_name_or_path="/orig/pretrain", model_type=None, lora_target=None),
        strategy_args=SimpleNamespace(strategy_name="megatron_infer"),
    )
    pipe_cfg = SimpleNamespace(
        resume_from_checkpoint=str(ckpt_dir),
        auto_resume=False,
        resume_weights_only_hf=True,
        use_critic=False,
        checkpoint_config={},
        actor_train=actor_cfg,
        reference=ref_cfg,
    )

    # 1. actor_train overwrites model_name_or_path = load_dir and calls verify_full_weights_match_masters().
    _reset_spies()
    actor_worker, _ = _make_worker(actor_cfg, "actor_train-0", "actor_train")
    actor_worker.initialize(pipe_cfg)
    assert seen["init_path"] == str(ckpt_dir)
    assert actor_worker.worker_config.model_args.model_name_or_path == str(ckpt_dir)
    assert seen["verify_called"] is True
    assert seen["load_called"] is False
    assert seen["offload_called"] is True
    assert len(validate_calls) == 1
    assert ckpt_downloads == [str(ckpt_dir)]

    # 2. reference keeps original pretrain path, skips validation/download/master check, emits frozen log.
    _reset_spies()
    ref_worker, ref_logger = _make_worker(ref_cfg, "reference-0", "reference")
    ref_worker.initialize(pipe_cfg)
    assert ref_worker.pipeline_config is pipe_cfg
    assert seen["init_path"] == "/orig/pretrain"
    assert ref_worker.worker_config.model_args.model_name_or_path == "/orig/pretrain"
    assert validate_calls == []
    assert ckpt_downloads == []
    assert base_downloads == ["/orig/pretrain"]
    assert seen["verify_called"] is False
    assert seen["load_called"] is False
    assert seen["offload_called"] is True
    assert any(
        msg == "reference-0 keeps frozen base weights from /orig/pretrain (ignoring checkpoint resume)"
        for _, msg in ref_logger.messages
    )

    # 3. Multi-teacher via _reference_configs (including deserialized copy with distinct identity).
    math_teacher = SimpleNamespace(
        name="teacher-math",
        model_args=SimpleNamespace(model_name_or_path="/orig/teacher-math", model_type=None, lora_target=None),
        strategy_args=SimpleNamespace(strategy_name="megatron_train"),
    )
    pipe_multi_priv = SimpleNamespace(
        resume_from_checkpoint=str(ckpt_dir),
        auto_resume=False,
        resume_weights_only_hf=True,
        use_critic=False,
        checkpoint_config={},
        actor_train=copy.deepcopy(actor_cfg),
        _reference_configs={"math": math_teacher},
    )
    for wc_variant in (math_teacher, copy.deepcopy(math_teacher)):
        _reset_spies()
        w, log = _make_worker(wc_variant, "teacher-math-0", "teacher-math")
        w.initialize(pipe_multi_priv)
        assert w.pipeline_config is pipe_multi_priv
        assert seen["init_path"] == "/orig/teacher-math"
        assert w.worker_config.model_args.model_name_or_path == "/orig/teacher-math"
        assert validate_calls == []
        assert ckpt_downloads == []
        assert seen["verify_called"] is False
        assert seen["load_called"] is False
        assert any(
            msg == "teacher-math-0 keeps frozen base weights from /orig/teacher-math (ignoring checkpoint resume)"
            for _, msg in log.messages
        )

    # 4. Multi-teacher via public reference_configs (no _reference_configs attr).
    code_teacher = SimpleNamespace(
        name="teacher-code",
        model_args=SimpleNamespace(model_name_or_path="/orig/teacher-code", model_type=None, lora_target=None),
        strategy_args=SimpleNamespace(strategy_name="megatron_train"),
    )
    pipe_multi_pub = SimpleNamespace(
        resume_from_checkpoint=str(ckpt_dir),
        auto_resume=False,
        resume_weights_only_hf=True,
        use_critic=False,
        checkpoint_config={},
        actor_train=copy.deepcopy(actor_cfg),
        reference_configs={"code": code_teacher},
    )
    for wc_variant in (code_teacher, copy.deepcopy(code_teacher)):
        _reset_spies()
        w, log = _make_worker(wc_variant, "teacher-code-0", "teacher-code")
        w.initialize(pipe_multi_pub)
        assert seen["init_path"] == "/orig/teacher-code"
        assert validate_calls == []
        assert ckpt_downloads == []
        assert seen["verify_called"] is False
        assert seen["load_called"] is False
        assert any(
            msg == "teacher-code-0 keeps frozen base weights from /orig/teacher-code (ignoring checkpoint resume)"
            for _, msg in log.messages
        )

    # 5. OPD single-teacher renamed name="teacher" (both direct and deserialized copy).
    opd_teacher = SimpleNamespace(
        name="teacher",
        model_args=SimpleNamespace(model_name_or_path="/orig/opd-teacher", model_type=None, lora_target=None),
        strategy_args=SimpleNamespace(strategy_name="fsdp2_infer"),
    )
    pipe_opd = SimpleNamespace(
        resume_from_checkpoint=str(ckpt_dir),
        auto_resume=False,
        resume_weights_only_hf=True,
        use_critic=False,
        checkpoint_config={},
        actor_train=copy.deepcopy(actor_cfg),
        reference=opd_teacher,
        _reference_configs={"default": opd_teacher},
    )
    for wc_variant in (opd_teacher, copy.deepcopy(opd_teacher)):
        _reset_spies()
        w, log = _make_worker(wc_variant, "teacher-0", "teacher")
        w.initialize(pipe_opd)
        assert seen["init_path"] == "/orig/opd-teacher"
        assert validate_calls == []
        assert ckpt_downloads == []
        assert seen["verify_called"] is False
        assert seen["load_called"] is False
        assert any(
            msg == "teacher-0 keeps frozen base weights from /orig/opd-teacher (ignoring checkpoint resume)"
            for _, msg in log.messages
        )


def test_actor_worker_initialize_reference_skips_exact_resume_and_load_checkpoint(monkeypatch):
    worker_mod = _load_base_worker_module(monkeypatch)

    ckpt_downloads: list[str] = []
    latest_ckpt_calls: list[Any] = []
    seen: dict[str, Any] = {}

    def _spy_worker_download(path, *args, **kwargs):
        ckpt_downloads.append(path)
        return path

    def _spy_get_latest_ckpt(cfg):
        latest_ckpt_calls.append(cfg)
        return "/ckpt/latest"

    class FakeStrategy:
        tokenizer = object()

        def __init__(self, worker):
            self.worker = worker

        def initialize(self, model_provider):
            seen["init_path"] = self.worker.worker_config.model_args.model_name_or_path

        def load_checkpoint(self, load_dir, tag="checkpoint"):
            seen["load_called"] = True
            seen["load_args"] = (load_dir, tag)

        def verify_full_weights_match_masters(self):
            seen["verify_called"] = True

        def offload_states(self):
            seen["offload_called"] = True

    monkeypatch.setattr(worker_mod, "download_model", _spy_worker_download)
    monkeypatch.setattr(worker_mod, "get_latest_ckpt", _spy_get_latest_ckpt)
    monkeypatch.setattr(worker_mod, "create_strategy", lambda worker: FakeStrategy(worker))

    def _make_worker(worker_cfg, worker_name: str, cluster_name: str):
        w = worker_mod.ActorWorker.__new__(worker_mod.ActorWorker)
        w.worker_config = worker_cfg
        w.worker_name = worker_name
        w.cluster_name = cluster_name
        w.local_rank = 0
        logger = _FakeLogger()
        _attach_fake_logger(w, logger)
        w._inflight_upload_lock = threading.Lock()
        w._inflight_upload_steps = {}
        w._logprobs_cache = {}
        w.pipeline_config = None
        w.strategy = None
        return w, logger

    actor_cfg = SimpleNamespace(
        name="actor_train",
        model_args=SimpleNamespace(model_name_or_path="/orig/base", model_type=None, lora_target=None),
        strategy_args=SimpleNamespace(strategy_name="megatron_train"),
    )
    ref_cfg = SimpleNamespace(
        name="reference",
        model_args=SimpleNamespace(model_name_or_path="/orig/base", model_type=None, lora_target=None),
        strategy_args=SimpleNamespace(strategy_name="megatron_infer"),
    )
    pipe_cfg = SimpleNamespace(
        resume_from_checkpoint="/ckpt",
        auto_resume=False,
        resume_weights_only_hf=False,
        use_critic=False,
        checkpoint_config={},
        actor_train=actor_cfg,
        reference=ref_cfg,
    )

    # Reference worker skips download_model("/ckpt") and never calls load_checkpoint.
    seen.update({"init_path": None, "load_called": False, "verify_called": False, "offload_called": False})
    ref_worker, ref_logger = _make_worker(ref_cfg, "reference-0", "reference")
    ref_worker.initialize(pipe_cfg)
    assert ref_worker.pipeline_config is pipe_cfg
    assert seen["init_path"] == "/orig/base"
    assert ckpt_downloads == []
    assert latest_ckpt_calls == []
    assert seen["load_called"] is False
    assert seen["verify_called"] is False
    assert seen["offload_called"] is True
    assert any(
        msg == "reference-0 keeps frozen base weights from /orig/base (ignoring checkpoint resume)"
        for _, msg in ref_logger.messages
    )

    # Also with auto_resume=True, reference skips get_latest_ckpt / download_model / load_checkpoint.
    pipe_auto = SimpleNamespace(
        resume_from_checkpoint=False,
        auto_resume=True,
        resume_weights_only_hf=False,
        use_critic=False,
        checkpoint_config={"output_dir": "/ckpt"},
        actor_train=actor_cfg,
        reference=ref_cfg,
    )
    seen.update({"init_path": None, "load_called": False, "verify_called": False, "offload_called": False})
    ref_worker_auto, _ = _make_worker(copy.deepcopy(ref_cfg), "reference-0", "reference")
    ref_worker_auto.initialize(pipe_auto)
    assert ckpt_downloads == []
    assert latest_ckpt_calls == []
    assert seen["load_called"] is False

    # Sanity contrast: actor_train in exact resume mode still downloads "/ckpt" and calls load_checkpoint.
    seen.update({"init_path": None, "load_called": False, "verify_called": False, "offload_called": False})
    actor_worker, _ = _make_worker(actor_cfg, "actor_train-0", "actor_train")
    actor_worker.initialize(pipe_cfg)
    assert ckpt_downloads == ["/ckpt"]
    assert seen["load_called"] is True
    assert seen["load_args"] == ("/ckpt", "checkpoint")


def test_is_reference_worker_config_protects_serialized_student_train_and_nameless_namespace(monkeypatch):
    worker_mod = _load_base_worker_module(monkeypatch)
    bp_mod = _load_base_pipeline_module(monkeypatch)

    for helper in (worker_mod._is_reference_worker_config, bp_mod._is_reference_worker_config):
        student_train_cfg = SimpleNamespace(
            name="student_train",
            model_args=SimpleNamespace(model_name_or_path="/orig/base"),
            strategy_args=SimpleNamespace(strategy_name="megatron_train"),
        )
        actor_train_cfg = SimpleNamespace(
            name="actor_train",
            model_args=SimpleNamespace(model_name_or_path="/orig/base"),
            strategy_args=SimpleNamespace(strategy_name="megatron_train"),
        )
        # OPD + LoRA style pipeline_config where student_train is shared in _reference_configs & reference.
        opd_lora_pipe = SimpleNamespace(
            student_train=student_train_cfg,
            actor_train=student_train_cfg,
            reference=student_train_cfg,
            _reference_configs={"reference": student_train_cfg},
        )
        # Direct object identity shared in _reference_configs must return False.
        assert helper(student_train_cfg, opd_lora_pipe) is False
        # Serialized/deserialized copy (distinct object identity) must ALSO return False.
        serialized_student = copy.deepcopy(student_train_cfg)
        assert serialized_student is not student_train_cfg
        assert helper(serialized_student, opd_lora_pipe) is False

        # Distinct actor_train copy must return False.
        actor_pipe = SimpleNamespace(
            actor_train=actor_train_cfg,
            reference=actor_train_cfg,
            _reference_configs={"reference": actor_train_cfg},
        )
        assert helper(actor_train_cfg, actor_pipe) is False
        serialized_actor = copy.deepcopy(actor_train_cfg)
        assert serialized_actor is not actor_train_cfg
        assert helper(serialized_actor, actor_pipe) is False

        # Custom-named student_train aliased into _reference_configs: both direct and deserialized return False.
        custom_student = SimpleNamespace(
            name="custom_student",
            strategy_args=SimpleNamespace(strategy_name="megatron_train"),
        )
        custom_pipe = SimpleNamespace(
            student_train=custom_student,
            reference=custom_student,
            _reference_configs={"reference": custom_student},
        )
        assert helper(custom_student, custom_pipe) is False
        assert helper(copy.deepcopy(custom_student), custom_pipe) is False

        # Nameless SimpleNamespace without .name or reference_configs returns False without AttributeError.
        nameless_wc = SimpleNamespace(model_args=SimpleNamespace(model_name_or_path="/orig/base"))
        nameless_pipe = SimpleNamespace(resume_from_checkpoint="/ckpt", auto_resume=False)
        assert helper(nameless_wc, nameless_pipe) is False
        assert helper(None, nameless_pipe) is False
        assert helper(nameless_wc, None) is False

        # Reference configs (standard, OPD renamed, multi-teacher, *_infer) return True.
        ref_wc = SimpleNamespace(name="reference", strategy_args=SimpleNamespace(strategy_name="megatron_infer"))
        teacher_wc = SimpleNamespace(name="teacher", strategy_args=SimpleNamespace(strategy_name="megatron_train"))
        infer_only_wc = SimpleNamespace(name="aux_eval", strategy_args=SimpleNamespace(strategy_name="fsdp2_infer"))
        normal_pipe = SimpleNamespace(
            actor_train=actor_train_cfg,
            reference=teacher_wc,
            _reference_configs={"default": teacher_wc},
        )
        assert helper(ref_wc, normal_pipe) is True
        assert helper(teacher_wc, normal_pipe) is True
        assert helper(copy.deepcopy(teacher_wc), normal_pipe) is True
        assert helper(infer_only_wc, normal_pipe) is True


def test_base_pipeline_download_models_skips_resume_ckpt_for_reference_only_node(monkeypatch):
    bp_mod = _load_base_pipeline_module(monkeypatch)

    dispatched: dict[str, set[str]] = {}

    class _FakeDownloadRemote:
        def __init__(self, pg_name: str):
            self._pg_name = pg_name

        def remote(self, model_name_or_paths):
            dispatched[self._pg_name] = set(model_name_or_paths)
            return self._pg_name

    class _FakeDownloadFn:
        @staticmethod
        def options(scheduling_strategy):
            return _FakeDownloadRemote(scheduling_strategy["pg"])

    monkeypatch.setattr(bp_mod, "PlacementGroupSchedulingStrategy", lambda placement_group: {"pg": placement_group})
    monkeypatch.setattr(bp_mod, "download_models", _FakeDownloadFn)
    monkeypatch.setattr(bp_mod, "ray", SimpleNamespace(get=lambda refs: list(refs)))

    actor_cfg = SimpleNamespace(
        name="actor_train",
        model_args=SimpleNamespace(model_name_or_path="/models/base"),
        strategy_args=SimpleNamespace(strategy_name="megatron_train"),
    )
    ref_cfg = SimpleNamespace(
        name="reference",
        model_args=SimpleNamespace(model_name_or_path="/models/base"),
        strategy_args=SimpleNamespace(strategy_name="megatron_infer"),
    )
    teacher_cfg = SimpleNamespace(
        name="teacher-math",
        model_args=SimpleNamespace(model_name_or_path="/models/teacher-math"),
        strategy_args=SimpleNamespace(strategy_name="fsdp2_infer"),
    )

    pipe = bp_mod.BasePipeline.__new__(bp_mod.BasePipeline)
    pipe.resume_from_checkpoint = "/ckpt/checkpoint-10"
    pipe.pipeline_config = SimpleNamespace(
        actor_train=actor_cfg,
        reference=ref_cfg,
        _reference_configs={"reference": ref_cfg, "math": teacher_cfg},
    )

    actor_cluster = SimpleNamespace(
        worker_config=actor_cfg,
        placement_groups=[[{"node_rank": 0, "placement_group": "pg-node-0"}]],
    )
    ref_only_cluster = SimpleNamespace(
        worker_config=ref_cfg,
        placement_groups=[[{"node_rank": 1, "placement_group": "pg-node-1"}]],
    )
    teacher_only_cluster = SimpleNamespace(
        worker_config=teacher_cfg,
        placement_groups=[[{"node_rank": 2, "placement_group": "pg-node-2"}]],
    )

    pipe.download_models(actor_cluster, ref_only_cluster, teacher_only_cluster)

    assert dispatched["pg-node-0"] == {"/models/base", "/ckpt/checkpoint-10"}
    assert dispatched["pg-node-1"] == {"/models/base"}
    assert dispatched["pg-node-2"] == {"/models/teacher-math"}

    # Colocated node (actor_train + reference on same node) still receives resume_from_checkpoint.
    dispatched.clear()
    ref_colocated = SimpleNamespace(
        worker_config=ref_cfg,
        placement_groups=[[{"node_rank": 0, "placement_group": "pg-node-0"}]],
    )
    pipe.download_models(ref_colocated, actor_cluster, ref_only_cluster)
    assert dispatched["pg-node-0"] == {"/models/base", "/ckpt/checkpoint-10"}
    assert dispatched["pg-node-1"] == {"/models/base"}
