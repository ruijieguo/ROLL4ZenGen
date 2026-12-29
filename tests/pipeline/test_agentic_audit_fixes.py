"""Unit tests for Wave 1 / Task 1 ROLL4ZenGen agentic audit fixes:
- P0-9 + H3: GiGPO state_group_id collision-free composite key, episode_scores
  traj_id deduplication (excluding _rise_padded), step_rewards RewardNormalizationConfig
  forwarding, and agentic_reward_norm singleton-group handling under batch std.
- P1-6 + P2-7a: ActorWorker.train_step dynamic-batching backward_steps accounting
  (regardless of one_step) and InferWorker.load_states_partial boolean is_model_in_gpu.
- P2-7b: agentic_actor_pg_worker per-row episode_scores alignment with duplicate traj_ids.
- P2-6 + P2-7c: agg_loss("token-mean") loss_mask masking + zero-token guard, and
  expand_to_token_level placing reward at the last response_mask == 1 token.
- P1-8: EnvironmentWorker.run_rollout_loop aborting & tearing down sibling env_managers
  before pool/proxy_executor shutdown when any env_manager raises.
"""

from __future__ import annotations

import asyncio
import importlib
import importlib.util
import math
import sys
import threading
import time
import types
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

ROLL_ROOT = Path(__file__).resolve().parents[2]


def _make_stub_module(name: str, **attrs: Any) -> types.ModuleType:
    mod = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(mod, key, value)
    return mod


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


_DTYPE_MAP = {
    "float32": np.float32,
    "float64": np.float64,
    "float16": np.float16,
    "bfloat16": np.float32,
    "int32": np.int32,
    "int64": np.int64,
    "long": np.int64,
    "bool": np.bool_,
}


def _np_dtype(dtype: Any) -> Any:
    if dtype is None:
        return None
    if isinstance(dtype, str):
        return _DTYPE_MAP[dtype]
    return dtype


def _dtype_name(np_dt: Any) -> str:
    dt = np.dtype(np_dt)
    if dt == np.bool_:
        return "bool"
    if dt == np.int64:
        return "int64"
    if dt == np.int32:
        return "int32"
    if dt == np.float64:
        return "float64"
    if dt == np.float16:
        return "float16"
    return "float32"


def _unwrap(val: Any) -> Any:
    return val._data if isinstance(val, _NumpyTensor) else val


def _unwrap_index(idx: Any) -> Any:
    if isinstance(idx, tuple):
        return tuple(_unwrap_index(x) for x in idx)
    if isinstance(idx, _NumpyTensor):
        return idx._data
    return idx


class _NumpyTensor:
    """Lightweight numpy-backed torch.Tensor double for offline unit testing."""

    def __init__(self, data: Any, dtype: str | None = None, device: Any = "cpu"):
        arr = _unwrap(data)
        if dtype is not None:
            arr = np.asarray(arr, dtype=_np_dtype(dtype))
            self.dtype = dtype
        else:
            arr = np.asarray(arr)
            if arr.dtype == np.float64:
                arr = arr.astype(np.float32)
            self.dtype = _dtype_name(arr.dtype)
        self._data = arr
        self.device = device if isinstance(device, SimpleNamespace) else SimpleNamespace(type=str(device))

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self._data.shape)

    def size(self, dim: int | None = None):
        if dim is None:
            return self.shape
        return self.shape[dim]

    def dim(self) -> int:
        return int(self._data.ndim)

    def numel(self) -> int:
        return int(self._data.size)

    def __len__(self) -> int:
        return int(self._data.shape[0])

    def clone(self) -> "_NumpyTensor":
        return _NumpyTensor(self._data.copy(), dtype=self.dtype, device=self.device)

    def contiguous(self) -> "_NumpyTensor":
        return _NumpyTensor(np.ascontiguousarray(self._data), dtype=self.dtype, device=self.device)

    def square(self) -> "_NumpyTensor":
        with np.errstate(over="ignore", invalid="ignore"):
            return _NumpyTensor(np.square(self._data.astype(np.float32)), dtype="float32", device=self.device)

    def detach(self) -> "_NumpyTensor":
        return self

    def cpu(self) -> "_NumpyTensor":
        return _NumpyTensor(self._data.copy(), dtype=self.dtype, device="cpu")

    def numpy(self) -> np.ndarray:
        return self._data

    def tolist(self):
        return self._data.tolist()

    def item(self):
        return self._data.item()

    def float(self) -> "_NumpyTensor":
        return _NumpyTensor(self._data.astype(np.float32), dtype="float32", device=self.device)

    def long(self) -> "_NumpyTensor":
        return _NumpyTensor(self._data.astype(np.int64), dtype="int64", device=self.device)

    def bool(self) -> "_NumpyTensor":
        return _NumpyTensor(self._data.astype(np.bool_), dtype="bool", device=self.device)

    def to(self, *args, dtype: str | None = None, device: Any = None) -> "_NumpyTensor":
        if args:
            if isinstance(args[0], str) and args[0] in _DTYPE_MAP:
                dtype = args[0]
            else:
                device = args[0]
        target_dtype = self.dtype if dtype is None else dtype
        target_device = self.device if device is None else device
        return _NumpyTensor(self._data.astype(_np_dtype(target_dtype)), dtype=target_dtype, device=target_device)

    def unsqueeze(self, dim: int) -> "_NumpyTensor":
        return _NumpyTensor(np.expand_dims(self._data, axis=dim), dtype=self.dtype, device=self.device)

    def squeeze(self, dim: int | None = None) -> "_NumpyTensor":
        arr = np.squeeze(self._data, axis=dim) if dim is not None else np.squeeze(self._data)
        return _NumpyTensor(arr, dtype=self.dtype, device=self.device)

    def expand_as(self, other: "_NumpyTensor") -> "_NumpyTensor":
        return _NumpyTensor(
            np.broadcast_to(self._data, other.shape).copy(),
            dtype=self.dtype,
            device=self.device,
        )

    def view(self, *shape: int) -> "_NumpyTensor":
        return _NumpyTensor(self._data.reshape(*shape), dtype=self.dtype, device=self.device)

    def reshape(self, *shape: int) -> "_NumpyTensor":
        return self.view(*shape)

    def flip(self, dims) -> "_NumpyTensor":
        return _NumpyTensor(np.flip(self._data, axis=dims).copy(), dtype=self.dtype, device=self.device)

    def mean(self, dim: int | None = None, axis: int | None = None, keepdim: bool = False) -> "_NumpyTensor":
        ax = dim if dim is not None else axis
        res = np.mean(self._data.astype(np.float32), axis=ax, keepdims=keepdim)
        return _NumpyTensor(res, dtype="float32", device=self.device)

    def std(self, dim: int | None = None, unbiased: bool = True, keepdim: bool = False) -> "_NumpyTensor":
        ddof = 1 if unbiased else 0
        if self._data.size <= ddof:
            return _NumpyTensor(np.float32(np.nan), dtype="float32", device=self.device)
        res = np.std(self._data.astype(np.float32), axis=dim, ddof=ddof, keepdims=keepdim)
        return _NumpyTensor(res, dtype="float32", device=self.device)

    def sum(self, dim: int | None = None, axis: int | None = None, keepdim: bool = False) -> "_NumpyTensor":
        ax = dim if dim is not None else axis
        res = np.sum(self._data, axis=ax, keepdims=keepdim)
        return _NumpyTensor(res, device=self.device)

    def max(self) -> "_NumpyTensor":
        return _NumpyTensor(np.max(self._data), dtype=self.dtype, device=self.device)

    def min(self) -> "_NumpyTensor":
        return _NumpyTensor(np.min(self._data), dtype=self.dtype, device=self.device)

    def abs(self) -> "_NumpyTensor":
        return _NumpyTensor(np.abs(self._data), dtype=self.dtype, device=self.device)

    def any(self, dim: int | None = None, keepdim: bool = False) -> "_NumpyTensor":
        res = np.any(self._data, axis=dim, keepdims=keepdim)
        return _NumpyTensor(res, dtype="bool", device=self.device)

    def clamp(self, min=None, max=None) -> "_NumpyTensor":
        return _NumpyTensor(np.clip(self._data, min, max), dtype=self.dtype, device=self.device)

    def exp(self) -> "_NumpyTensor":
        with np.errstate(over="ignore", invalid="ignore"):
            return _NumpyTensor(np.exp(self._data.astype(np.float32)), dtype="float32", device=self.device)

    def __pow__(self, other) -> "_NumpyTensor":
        return _NumpyTensor(self._data ** _unwrap(other), dtype="float32", device=self.device)

    def __getitem__(self, item) -> "_NumpyTensor":
        return _NumpyTensor(self._data[_unwrap_index(item)], dtype=self.dtype, device=self.device)

    def __setitem__(self, item, value) -> None:
        self._data[_unwrap_index(item)] = _unwrap(value)

    def __add__(self, other) -> "_NumpyTensor":
        return _NumpyTensor(self._data + _unwrap(other), device=self.device)

    def __radd__(self, other) -> "_NumpyTensor":
        return _NumpyTensor(_unwrap(other) + self._data, device=self.device)

    def __sub__(self, other) -> "_NumpyTensor":
        return _NumpyTensor(self._data - _unwrap(other), device=self.device)

    def __rsub__(self, other) -> "_NumpyTensor":
        return _NumpyTensor(_unwrap(other) - self._data, device=self.device)

    def __mul__(self, other) -> "_NumpyTensor":
        return _NumpyTensor(self._data * _unwrap(other), device=self.device)

    def __rmul__(self, other) -> "_NumpyTensor":
        return _NumpyTensor(_unwrap(other) * self._data, device=self.device)

    def __truediv__(self, other) -> "_NumpyTensor":
        with np.errstate(divide="ignore", invalid="ignore"):
            return _NumpyTensor(self._data / _unwrap(other), dtype="float32", device=self.device)

    def __neg__(self) -> "_NumpyTensor":
        return _NumpyTensor(-self._data, dtype=self.dtype, device=self.device)

    def __gt__(self, other) -> "_NumpyTensor":
        return _NumpyTensor(self._data > _unwrap(other), dtype="bool", device=self.device)

    def __ge__(self, other) -> "_NumpyTensor":
        return _NumpyTensor(self._data >= _unwrap(other), dtype="bool", device=self.device)

    def __lt__(self, other) -> "_NumpyTensor":
        return _NumpyTensor(self._data < _unwrap(other), dtype="bool", device=self.device)

    def __le__(self, other) -> "_NumpyTensor":
        return _NumpyTensor(self._data <= _unwrap(other), dtype="bool", device=self.device)

    def __eq__(self, other) -> "_NumpyTensor":
        return _NumpyTensor(self._data == _unwrap(other), dtype="bool", device=self.device)

    def __and__(self, other) -> "_NumpyTensor":
        return _NumpyTensor(np.logical_and(self._data, _unwrap(other)), dtype="bool", device=self.device)

    def __or__(self, other) -> "_NumpyTensor":
        return _NumpyTensor(np.logical_or(self._data, _unwrap(other)), dtype="bool", device=self.device)

    def __invert__(self) -> "_NumpyTensor":
        return _NumpyTensor(np.logical_not(self._data), dtype="bool", device=self.device)

    def __bool__(self) -> bool:
        return bool(self._data.item())


class _FakeTensorDict(dict):
    def __init__(self, source: dict[str, _NumpyTensor], batch_size: tuple[int, ...] | list[int]):
        super().__init__(source)
        self.batch_size = tuple(batch_size)
        self.device = SimpleNamespace(type="cpu")

    def __getitem__(self, key):
        if isinstance(key, str):
            return super().__getitem__(key)
        idx = _unwrap_index(key)
        sub = {k: v[idx] for k, v in self.items()}
        new_bs = len(next(iter(sub.values()))) if sub else 0
        return _FakeTensorDict(sub, batch_size=(new_bs,))


class _FakeDataProto:
    def __init__(
        self,
        batch: _FakeTensorDict | None = None,
        non_tensor_batch: dict[str, np.ndarray] | None = None,
        meta_info: dict[str, Any] | None = None,
    ):
        self.batch = batch
        self.non_tensor_batch = dict(non_tensor_batch or {})
        self.meta_info = dict(meta_info or {})

    def __len__(self) -> int:
        if self.batch is not None:
            return int(self.batch.batch_size[0])
        if self.non_tensor_batch:
            return len(next(iter(self.non_tensor_batch.values())))
        return 0

    def to(self, device):
        return self

    def pop(self, key: str):
        return self.batch.pop(key)

    @classmethod
    def from_dict(cls, tensors: dict[str, _NumpyTensor], non_tensors=None, meta_info=None):
        bs = len(next(iter(tensors.values()))) if tensors else 0
        td = _FakeTensorDict(dict(tensors), batch_size=(bs,))
        return cls(batch=td, non_tensor_batch=non_tensors or {}, meta_info=meta_info or {})

    def select_idxs(self, idxs) -> "_FakeDataProto":
        idxs_np = np.asarray(_unwrap(idxs), dtype=np.int64)
        sub_batch = None
        if self.batch is not None:
            sub_batch = _FakeTensorDict(
                {k: _NumpyTensor(v._data[idxs_np], dtype=v.dtype, device=v.device) for k, v in self.batch.items()},
                batch_size=(len(idxs_np),),
            )
        sub_nt = {k: np.asarray(v, dtype=object)[idxs_np] for k, v in self.non_tensor_batch.items()}
        return _FakeDataProto(batch=sub_batch, non_tensor_batch=sub_nt, meta_info=dict(self.meta_info))

    def group_by(self, keys: str | list[str]) -> dict[str, "_FakeDataProto"]:
        key_list = [keys] if isinstance(keys, str) else list(keys)
        groups: dict[str, list[int]] = defaultdict(list)
        for idx in range(len(self)):
            parts = []
            for key in key_list:
                if self.batch is not None and key in self.batch:
                    parts.append(str(self.batch[key][idx].numpy()))
                elif key in self.non_tensor_batch:
                    parts.append(str(self.non_tensor_batch[key][idx]))
                else:
                    raise KeyError(f"Grouping key '{key}' not found")
            gkey = "|".join(parts) if len(parts) > 1 else parts[0]
            groups[gkey].append(idx)
        return {gkey: self.select_idxs(indices) for gkey, indices in groups.items()}

    def reorder(self, indices) -> None:
        idxs_np = np.asarray(_unwrap(indices), dtype=np.int64)
        if self.batch is not None:
            self.batch = _FakeTensorDict(
                {k: _NumpyTensor(v._data[idxs_np], dtype=v.dtype, device=v.device) for k, v in self.batch.items()},
                batch_size=(len(idxs_np),),
            )
        self.non_tensor_batch = {
            k: np.asarray(v, dtype=object)[idxs_np] for k, v in self.non_tensor_batch.items()
        }

    @classmethod
    def concat(cls, protos: list["_FakeDataProto"]) -> "_FakeDataProto":
        batch_keys = list(protos[0].batch.keys()) if protos and protos[0].batch is not None else []
        merged_tensors = {}
        for k in batch_keys:
            dtype = protos[0].batch[k].dtype
            arrs = [p.batch[k]._data for p in protos]
            merged_tensors[k] = _NumpyTensor(np.concatenate(arrs, axis=0), dtype=dtype)
        total_bs = sum(len(p) for p in protos)
        merged_batch = _FakeTensorDict(merged_tensors, batch_size=(total_bs,)) if batch_keys else None

        nt_keys = list(protos[0].non_tensor_batch.keys()) if protos else []
        merged_nt = {}
        for k in nt_keys:
            arrs = [np.asarray(p.non_tensor_batch[k], dtype=object) for p in protos]
            merged_nt[k] = np.concatenate(arrs, axis=0)

        merged_meta = {}
        for p in protos:
            merged_meta.update(p.meta_info)
        return cls(batch=merged_batch, non_tensor_batch=merged_nt, meta_info=merged_meta)


def _install_fake_torch(monkeypatch):
    class _NoGrad:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def __call__(self, fn):
            return fn

    def _no_grad(fn=None):
        if fn is None:
            return _NoGrad()
        return fn

    def _shape_arg(args):
        if len(args) == 1 and isinstance(args[0], (tuple, list)):
            return tuple(args[0])
        return tuple(args)

    def _arange(*args, dtype="int64", device="cpu"):
        return _NumpyTensor(np.arange(*args, dtype=_np_dtype(dtype)), dtype=dtype, device=device)

    def _argsort(t):
        return _NumpyTensor(np.argsort(_unwrap(t)), dtype="int64", device=t.device)

    def _argmax(t, dim=-1):
        return _NumpyTensor(np.argmax(_unwrap(t), axis=dim), dtype="int64", device=t.device)

    def _where(cond, x=None, y=None):
        if x is None and y is None:
            return tuple(_NumpyTensor(arr, dtype="int64") for arr in np.where(_unwrap(cond)))
        return _NumpyTensor(np.where(_unwrap(cond), _unwrap(x), _unwrap(y)))

    def _zeros(*shape, dtype="float32", device="cpu"):
        return _NumpyTensor(np.zeros(_shape_arg(shape), dtype=_np_dtype(dtype)), dtype=dtype, device=device)

    def _ones(*shape, dtype="float32", device="cpu"):
        return _NumpyTensor(np.ones(_shape_arg(shape), dtype=_np_dtype(dtype)), dtype=dtype, device=device)

    def _zeros_like(t, dtype=None, device=None):
        dt = t.dtype if dtype is None else dtype
        dev = t.device if device is None else device
        return _NumpyTensor(np.zeros_like(t._data, dtype=_np_dtype(dt)), dtype=dt, device=dev)

    def _ones_like(t, dtype=None, device=None):
        dt = t.dtype if dtype is None else dtype
        dev = t.device if device is None else device
        return _NumpyTensor(np.ones_like(t._data, dtype=_np_dtype(dt)), dtype=dt, device=dev)

    def _empty_like(t, dtype=None, device=None):
        dt = t.dtype if dtype is None else dtype
        dev = t.device if device is None else device
        return _NumpyTensor(np.empty_like(t._data, dtype=_np_dtype(dt)), dtype=dt, device=dev)

    def _from_numpy(arr):
        return _NumpyTensor(np.asarray(arr).copy())

    def _as_tensor(val, dtype=None, device="cpu"):
        return _NumpyTensor(val, dtype=dtype, device=device)

    def _tensor(val, dtype=None, device="cpu"):
        return _NumpyTensor(val, dtype=dtype, device=device)

    def _clamp(t, min=None, max=None):
        return t.clamp(min=min, max=max)

    def _any(t, dim=None, keepdim=False):
        return t.any(dim=dim, keepdim=keepdim)

    def _max(t, other=None):
        if other is not None:
            return _NumpyTensor(np.maximum(_unwrap(t), _unwrap(other)), dtype=t.dtype, device=t.device)
        return t.max()

    def _min(t, other=None):
        if other is not None:
            return _NumpyTensor(np.minimum(_unwrap(t), _unwrap(other)), dtype=t.dtype, device=t.device)
        return t.min()

    def _exp(t):
        return t.exp()

    def _cat(tensors, dim=0):
        return _NumpyTensor(np.concatenate([_unwrap(t) for t in tensors], axis=dim), dtype=tensors[0].dtype)

    def _stack(tensors, dim=0):
        return _NumpyTensor(np.stack([_unwrap(t) for t in tensors], axis=dim), dtype=tensors[0].dtype)

    def _diff(t, prepend=None):
        if prepend is not None:
            arr = np.concatenate([_unwrap(prepend), _unwrap(t)], axis=0)
        else:
            arr = _unwrap(t)
        return _NumpyTensor(np.diff(arr), dtype=t.dtype, device=t.device)

    def _lt(a, b):
        return _NumpyTensor(_unwrap(a) < _unwrap(b), dtype="bool")

    fake_autograd_fn = _make_stub_module(
        "torch.autograd.function",
        once_differentiable=lambda fn: fn,
    )
    fake_autograd = _make_stub_module(
        "torch.autograd",
        Function=type("Function", (), {}),
        function=fake_autograd_fn,
    )
    fake_nn_functional = _make_stub_module("torch.nn.functional")
    fake_nn = _make_stub_module("torch.nn", Module=object, functional=fake_nn_functional)
    fake_dist = _make_stub_module(
        "torch.distributed",
        ReduceOp=SimpleNamespace(MAX="MAX", SUM="SUM"),
        is_initialized=lambda: False,
        get_rank=lambda *a, **kw: 0,
        get_world_size=lambda *a, **kw: 1,
    )
    fake_torch = _make_stub_module(
        "torch",
        Tensor=_NumpyTensor,
        dtype=str,
        device=lambda d: SimpleNamespace(type=str(d)),
        float16="float16",
        float32="float32",
        float64="float64",
        bfloat16="bfloat16",
        long="int64",
        int32="int32",
        int64="int64",
        bool="bool",
        nn=fake_nn,
        autograd=fake_autograd,
        distributed=fake_dist,
        no_grad=_no_grad,
        is_tensor=lambda x: isinstance(x, _NumpyTensor),
        arange=_arange,
        argsort=_argsort,
        argmax=_argmax,
        where=_where,
        zeros=_zeros,
        ones=_ones,
        zeros_like=_zeros_like,
        ones_like=_ones_like,
        empty_like=_empty_like,
        from_numpy=_from_numpy,
        as_tensor=_as_tensor,
        tensor=_tensor,
        clamp=_clamp,
        any=_any,
        max=_max,
        min=_min,
        exp=_exp,
        cat=_cat,
        stack=_stack,
        diff=_diff,
        lt=_lt,
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "torch.nn", fake_nn)
    monkeypatch.setitem(sys.modules, "torch.nn.functional", fake_nn_functional)
    monkeypatch.setitem(sys.modules, "torch.autograd", fake_autograd)
    monkeypatch.setitem(sys.modules, "torch.autograd.function", fake_autograd_fn)
    monkeypatch.setitem(sys.modules, "torch.distributed", fake_dist)
    return fake_torch


def _load_functionals_and_agentic_utils(monkeypatch):
    fake_torch = _install_fake_torch(monkeypatch)
    fake_logger = _FakeLogger()

    stubs = {
        "tensordict": _make_stub_module("tensordict", TensorDict=_FakeTensorDict),
        "omegaconf": _make_stub_module("omegaconf", DictConfig=dict),
        "imageio": _make_stub_module("imageio"),
        "codetiming": _make_stub_module("codetiming", Timer=_FakeTimer),
        "roll": _make_stub_module("roll"),
        "roll.configs": _make_stub_module("roll.configs"),
        "roll.configs.base_config": _make_stub_module(
            "roll.configs.base_config", PPOConfig=type("PPOConfig", (), {}), RouterArguments=object
        ),
        "roll.configs.worker_config": _make_stub_module(
            "roll.configs.worker_config", WorkerConfig=type("WorkerConfig", (), {})
        ),
        "roll.datasets": _make_stub_module("roll.datasets"),
        "roll.datasets.chat_template": _make_stub_module(
            "roll.datasets.chat_template", get_chat_template=lambda *a, **kw: None
        ),
        "roll.distributed": _make_stub_module("roll.distributed"),
        "roll.distributed.scheduler": _make_stub_module("roll.distributed.scheduler"),
        "roll.distributed.scheduler.protocol": _make_stub_module(
            "roll.distributed.scheduler.protocol", DataProto=_FakeDataProto
        ),
        "roll.pipeline": _make_stub_module("roll.pipeline"),
        "roll.pipeline.agentic": _make_stub_module("roll.pipeline.agentic"),
        "roll.pipeline.rlvr": _make_stub_module("roll.pipeline.rlvr"),
        "roll.pipeline.rlvr.rlvr_config": _make_stub_module("roll.pipeline.rlvr.rlvr_config", RLVRConfig=object),
        "roll.pipeline.rlvr.utils": _make_stub_module("roll.pipeline.rlvr.utils", DUMPING_FUNC=[]),
        "roll.platforms": _make_stub_module(
            "roll.platforms", current_platform=SimpleNamespace(device_type="cpu")
        ),
        "roll.utils": _make_stub_module("roll.utils"),
        "roll.utils.kl_controller": _make_stub_module("roll.utils.kl_controller", AdaptiveKLController=object),
        "roll.utils.logging": _make_stub_module("roll.utils.logging", get_logger=lambda: fake_logger),
    }
    for name, mod in stubs.items():
        monkeypatch.setitem(sys.modules, name, mod)

    agentic_cfg_mod = _load_file_module(
        "roll.pipeline.agentic.agentic_config",
        ROLL_ROOT / "roll" / "pipeline" / "agentic" / "agentic_config.py",
    )
    functionals_mod = _load_file_module(
        "roll.utils.functionals",
        ROLL_ROOT / "roll" / "utils" / "functionals.py",
    )
    agentic_utils_mod = _load_file_module(
        "roll.pipeline.agentic.utils",
        ROLL_ROOT / "roll" / "pipeline" / "agentic" / "utils.py",
    )
    return fake_torch, agentic_cfg_mod, functionals_mod, agentic_utils_mod


def _load_base_worker_and_pg_worker(monkeypatch):
    fake_torch, agentic_cfg_mod, functionals_mod, agentic_utils_mod = _load_functionals_and_agentic_utils(monkeypatch)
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

    def _register(*args, **kwargs):
        def decorator(fn):
            fn._dispatch_mode = kwargs.get("dispatch_mode")
            return fn
        return decorator

    extra_stubs = {
        "ray": _make_stub_module("ray", get=lambda x: x),
        "tqdm": _make_stub_module("tqdm", tqdm=lambda it, **kw: it),
        "roll.distributed.executor": _make_stub_module("roll.distributed.executor"),
        "roll.distributed.executor.worker": _make_stub_module("roll.distributed.executor.worker", Worker=_FakeWorker),
        "roll.distributed.scheduler.decorator": _make_stub_module(
            "roll.distributed.scheduler.decorator", Dispatch=_FakeDispatch, register=_register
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
        "roll.utils.nccl_suspend": _make_stub_module(
            "roll.utils.nccl_suspend", resume_nccl_communicators=lambda: None
        ),
        "roll.utils.offload_states": _make_stub_module(
            "roll.utils.offload_states",
            OffloadStateType=SimpleNamespace(model_params="model_params", other_params="other_params"),
        ),
        "roll.utils.train_infer_corrections": _make_stub_module(
            "roll.utils.train_infer_corrections",
            compute_train_infer_correction=lambda **kw: (None, None, {}),
        ),
    }
    for name, mod in extra_stubs.items():
        monkeypatch.setitem(sys.modules, name, mod)

    base_worker_mod = _load_file_module(
        "roll.pipeline.base_worker",
        ROLL_ROOT / "roll" / "pipeline" / "base_worker.py",
    )
    pg_worker_mod = _load_file_module(
        "roll.pipeline.agentic.agentic_actor_pg_worker",
        ROLL_ROOT / "roll" / "pipeline" / "agentic" / "agentic_actor_pg_worker.py",
    )
    return fake_torch, functionals_mod, base_worker_mod, pg_worker_mod


def _load_environment_worker_module(monkeypatch):
    fake_logger = _FakeLogger()

    class _FakeDispatch:
        ONE_TO_ALL = "ONE_TO_ALL"

    class _FakeWorker:
        def __init__(self, worker_config=None):
            self.worker_config = worker_config
            self.rank = 0
            self.logger = fake_logger

        def initialize(self, pipeline_config):
            self.pipeline_config = pipeline_config

    def _register(*args, **kwargs):
        def decorator(fn):
            return fn
        return decorator

    stubs = {
        "transformers": _make_stub_module("transformers", PreTrainedTokenizer=object, ProcessorMixin=object),
        "roll": _make_stub_module("roll"),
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
        "roll.models": _make_stub_module("roll.models"),
        "roll.models.model_providers": _make_stub_module(
            "roll.models.model_providers",
            default_tokenizer_provider=lambda *a, **kw: None,
            default_processor_provider=lambda *a, **kw: None,
            get_extra_data_provider=lambda *a, **kw: None,
        ),
        "roll.pipeline": _make_stub_module("roll.pipeline"),
        "roll.pipeline.agentic": _make_stub_module("roll.pipeline.agentic"),
        "roll.pipeline.agentic.agentic_config": _make_stub_module(
            "roll.pipeline.agentic.agentic_config", EnvManagerConfig=object
        ),
        "roll.pipeline.agentic.env_manager": _make_stub_module("roll.pipeline.agentic.env_manager"),
        "roll.pipeline.agentic.env_manager.base_env_manager": _make_stub_module(
            "roll.pipeline.agentic.env_manager.base_env_manager", BaseEnvManager=object
        ),
        "roll.pipeline.agentic.proxy": _make_stub_module("roll.pipeline.agentic.proxy"),
        "roll.pipeline.agentic.proxy.router": _make_stub_module(
            "roll.pipeline.agentic.proxy.router", create_proxy_router=lambda: None
        ),
        "roll.pipeline.agentic.proxy.proxy_server": _make_stub_module(
            "roll.pipeline.agentic.proxy.proxy_server", ProxyServer=object
        ),
        "roll.utils": _make_stub_module("roll.utils"),
        "roll.utils.checkpoint_manager": _make_stub_module(
            "roll.utils.checkpoint_manager", download_model=lambda p: p
        ),
        "roll.utils.context_managers": _make_stub_module(
            "roll.utils.context_managers", local_profiler=lambda: nullcontext()
        ),
        "roll.utils.import_utils": _make_stub_module(
            "roll.utils.import_utils", safe_import_class=lambda *a, **kw: None
        ),
    }
    for name, mod in stubs.items():
        monkeypatch.setitem(sys.modules, name, mod)
    return _load_file_module(
        "_test_audit_environment_worker",
        ROLL_ROOT / "roll" / "pipeline" / "agentic" / "environment_worker.py",
    )


# ---------------------------------------------------------------------------
# 1. P0-9 + H3: GiGPO state_group_id, episode deduplication, config forwarding,
#    and agentic_reward_norm singleton-group handling
# ---------------------------------------------------------------------------


def test_p0_9_build_state_group_composite_key_prevents_collisions(monkeypatch):
    fake_torch, _, _, utils_mod = _load_functionals_and_agentic_utils(monkeypatch)

    batch = _FakeDataProto.from_dict(
        tensors={"scores": fake_torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])},
        non_tensors={
            # Rows 0 & 1: same traj_group_id and same step_0 hash -> MUST match.
            # Row 2: different traj_group_id with identical step_0 hash -> MUST NOT collide.
            # Rows 3 & 4: underscore delimiter ambiguity ("a_b","c") vs ("a","b_c") -> MUST NOT collide.
            # Rows 5 & 6: colon delimiter ambiguity ("a:b","c") vs ("a","b:c") -> MUST NOT collide.
            "traj_group_id": np.array(["grp_1", "grp_1", "grp_2", "a_b", "a", "a:b", "a"], dtype=object),
            "state_hash": np.array(["step_0", "step_0", "step_0", "c", "b_c", "c", "b:c"], dtype=object),
        },
    )

    out = utils_mod.build_state_group(batch)
    sgids = out.non_tensor_batch["state_group_id"].tolist()

    # Row order preserved
    assert out.batch["scores"].tolist() == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
    # Same (traj_group_id, state_hash) matches
    assert sgids[0] == sgids[1]
    # Different traj_group_ids with identical state_hash never collide
    assert sgids[0] != sgids[2]
    # Delimiter-ambiguity pairs never collide
    assert sgids[3] != sgids[4]
    assert sgids[5] != sgids[6]
    # All 6 distinct (traj_group_id, state_hash) pairs are unique
    assert len(set(sgids)) == 6


def test_p0_9_gigpo_episode_dedup_excludes_padded_and_forwards_norm_config(monkeypatch):
    fake_torch, cfg_mod, _, utils_mod = _load_functionals_and_agentic_utils(monkeypatch)

    # Group G1 has:
    # - Row 0: PADDED copy of T1 placed BEFORE real T1 rows (simulating batch_balance reorder),
    #          with isolated traj_group_id="__rise_pad_0" and _rise_padded=True.
    # - Rows 1..5: T1 (5 turns, episode_score=1.0)
    # - Row 6:     T2 (1 turn,  episode_score=0.0)
    # Group G2 has:
    # - Row 7: T3 (1 turn, episode_score=1.0, state_hash="step_0" - same hash as G1!)
    # - Row 8: T4 (1 turn, episode_score=0.0, state_hash="step_0")
    batch = _FakeDataProto.from_dict(
        tensors={
            "step_rewards": fake_torch.tensor([99.0, 1.0, 0.5, 0.2, 0.1, 0.0, 0.0, 10.0, 20.0]),
        },
        non_tensors={
            "traj_id": np.array(["T1", "T1", "T1", "T1", "T1", "T1", "T2", "T3", "T4"], dtype=object),
            "traj_group_id": np.array(
                ["__rise_pad_0", "G1", "G1", "G1", "G1", "G1", "G1", "G2", "G2"], dtype=object
            ),
            "episode_scores": np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0], dtype=object),
            "state_hash": np.array(
                ["__rise_pad_0", "step_0", "s1", "s2", "s3", "s4", "step_0", "step_0", "step_0"], dtype=object
            ),
            "_rise_padded": np.array(
                [True, False, False, False, False, False, False, False, False], dtype=object
            ),
        },
    )

    rn_cfg = cfg_mod.RewardNormalizationConfig(
        grouping="traj_group_id",
        method="identity",
        norm_mean_type="group",
        norm_std_type="batch",
        global_scale_factor=2.5,
        global_shift_value=-0.25,
    )
    pipeline_cfg = SimpleNamespace(
        adv_estimator="gigpo",
        reward_normalization=rn_cfg,
        episode_reward_weight=1.0,
        step_reward_weight=1.0,
        reward_clip=None,
    )

    observed_norm_configs = []
    orig_norm = utils_mod.agentic_reward_norm

    def spy_norm(batch, reward_normalization):
        observed_norm_configs.append(reward_normalization)
        return orig_norm(batch, reward_normalization)

    monkeypatch.setattr(utils_mod, "agentic_reward_norm", spy_norm)

    out, _ = utils_mod.compute_response_level_rewards(batch, pipeline_cfg)

    # Verify Step 3 forwarded ALL RewardNormalizationConfig fields with grouping="state_group_id"
    assert len(observed_norm_configs) == 2
    step_cfg = observed_norm_configs[1]
    assert step_cfg.grouping == "state_group_id"
    assert step_cfg.method == "identity"
    assert step_cfg.norm_mean_type == "group"
    assert step_cfg.norm_std_type == "batch"
    assert step_cfg.global_scale_factor == 2.5
    assert step_cfg.global_shift_value == -0.25

    # Verify Step 1 deduplicated T1/T2/T3/T4 (1 entry per real traj_id, padded row 0 excluded).
    # Deduplicated real episode scores: [1.0 (T1,G1), 0.0 (T2,G1), 1.0 (T3,G2), 0.0 (T4,G2)]
    # Group means for both G1 and G2 are 0.5 (NOT 5/6 = 0.8333 from T1's 5 turns!).
    # Batch std (ddof=1) of [1, 0, 1, 0] = sqrt(1/3).
    expected_batch_std = float(np.std(np.array([1.0, 0.0, 1.0, 0.0], dtype=np.float32), ddof=1))
    expected_pos = (1.0 - 0.5) / (expected_batch_std + 1e-6)
    expected_neg = (0.0 - 0.5) / (expected_batch_std + 1e-6)

    ep_norm = out.batch["episode_rewards_norm"].tolist()
    assert ep_norm[0] == pytest.approx(0.0, abs=1e-6)  # padded row gets 0.0
    for idx in range(1, 6):
        assert ep_norm[idx] == pytest.approx(expected_pos, rel=1e-5)  # all 5 turns of T1
    assert ep_norm[6] == pytest.approx(expected_neg, rel=1e-5)  # T2
    assert ep_norm[7] == pytest.approx(expected_pos, rel=1e-5)  # T3
    assert ep_norm[8] == pytest.approx(expected_neg, rel=1e-5)  # T4

    # Verify Step 3 did NOT merge G1's step_0 (rows 1, 6: values 1.0, 0.0 -> mean 0.5)
    # with G2's step_0 (rows 7, 8: values 10.0, 20.0 -> mean 15.0).
    step_norm = out.batch["step_rewards_norm"].tolist()
    step_batch_std = float(np.std(batch.batch["step_rewards"].numpy(), ddof=1))
    assert step_norm[1] == pytest.approx((1.0 - 0.5) / (step_batch_std + 1e-6), rel=1e-5)
    assert step_norm[6] == pytest.approx((0.0 - 0.5) / (step_batch_std + 1e-6), rel=1e-5)
    assert step_norm[7] == pytest.approx((10.0 - 15.0) / (step_batch_std + 1e-6), rel=1e-5)
    assert step_norm[8] == pytest.approx((20.0 - 15.0) / (step_batch_std + 1e-6), rel=1e-5)


def test_h3_agentic_reward_norm_singleton_group_combinations(monkeypatch):
    fake_torch, cfg_mod, _, utils_mod = _load_functionals_and_agentic_utils(monkeypatch)

    def _make_batch():
        # Group A is a singleton ([2.0]); Group B has 2 items ([0.0, 1.0]).
        return _FakeDataProto.from_dict(
            tensors={"scores": fake_torch.tensor([2.0, 0.0, 1.0])},
            non_tensors={"state_group_id": np.array(["A", "B", "B"], dtype=object)},
        )

    batch_mean = 1.0
    batch_std = float(np.std(np.array([2.0, 0.0, 1.0], dtype=np.float32), ddof=1))  # 1.0
    group_b_std = float(np.std(np.array([0.0, 1.0], dtype=np.float32), ddof=1))

    # 1. norm_mean_type="batch", norm_std_type="batch": singleton A MUST NOT be zeroed!
    out_bb = utils_mod.agentic_reward_norm(
        _make_batch(),
        cfg_mod.RewardNormalizationConfig(
            grouping="state_group_id", norm_mean_type="batch", norm_std_type="batch"
        ),
    ).tolist()
    assert out_bb[0] == pytest.approx((2.0 - batch_mean) / (batch_std + 1e-6), rel=1e-5)
    assert out_bb[1] == pytest.approx((0.0 - batch_mean) / (batch_std + 1e-6), rel=1e-5)
    assert out_bb[2] == pytest.approx((1.0 - batch_mean) / (batch_std + 1e-6), rel=1e-5)

    # 2. norm_mean_type=None, norm_std_type="batch": singleton A MUST NOT be zeroed!
    out_nb = utils_mod.agentic_reward_norm(
        _make_batch(),
        cfg_mod.RewardNormalizationConfig(
            grouping="state_group_id", norm_mean_type=None, norm_std_type="batch"
        ),
    ).tolist()
    assert out_nb[0] == pytest.approx(2.0 / (batch_std + 1e-6), rel=1e-5)
    assert out_nb[1] == pytest.approx(0.0, abs=1e-6)
    assert out_nb[2] == pytest.approx(1.0 / (batch_std + 1e-6), rel=1e-5)

    # 3. norm_mean_type="group", norm_std_type="batch": B uses batch_std, singleton A is 0 (2-2=0).
    out_gb = utils_mod.agentic_reward_norm(
        _make_batch(),
        cfg_mod.RewardNormalizationConfig(
            grouping="state_group_id", norm_mean_type="group", norm_std_type="batch"
        ),
    ).tolist()
    assert out_gb[0] == pytest.approx(0.0, abs=1e-6)
    assert out_gb[1] == pytest.approx((0.0 - 0.5) / (batch_std + 1e-6), rel=1e-5)
    assert out_gb[2] == pytest.approx((1.0 - 0.5) / (batch_std + 1e-6), rel=1e-5)

    # 4. norm_mean_type="group", norm_std_type="group": singleton A is zeroed (no NaN); B uses group_b_std.
    out_gg = utils_mod.agentic_reward_norm(
        _make_batch(),
        cfg_mod.RewardNormalizationConfig(
            grouping="state_group_id", norm_mean_type="group", norm_std_type="group"
        ),
    ).tolist()
    assert out_gg[0] == 0.0 and not math.isnan(out_gg[0])
    assert out_gg[1] == pytest.approx((0.0 - 0.5) / (group_b_std + 1e-6), rel=1e-5)
    assert out_gg[2] == pytest.approx((1.0 - 0.5) / (group_b_std + 1e-6), rel=1e-5)

    # 5. norm_mean_type="batch", norm_std_type="group": singleton A has undefined group std -> 0.0 (no NaN).
    out_bg = utils_mod.agentic_reward_norm(
        _make_batch(),
        cfg_mod.RewardNormalizationConfig(
            grouping="state_group_id", norm_mean_type="batch", norm_std_type="group"
        ),
    ).tolist()
    assert out_bg[0] == 0.0 and not math.isnan(out_bg[0])
    assert out_bg[1] == pytest.approx((0.0 - batch_mean) / (group_b_std + 1e-6), rel=1e-5)

    # 6. norm_mean_type="batch", norm_std_type=None: singleton A gets 2.0 - batch_mean (not zeroed).
    out_bn = utils_mod.agentic_reward_norm(
        _make_batch(),
        cfg_mod.RewardNormalizationConfig(
            grouping="state_group_id", norm_mean_type="batch", norm_std_type=None
        ),
    ).tolist()
    assert out_bn[0] == pytest.approx(2.0 - batch_mean, rel=1e-5)

    # 7. Entire batch has only 1 sample with norm_std_type="batch": zeroed cleanly (no NaN).
    single_batch = _FakeDataProto.from_dict(
        tensors={"scores": fake_torch.tensor([3.0])},
        non_tensors={"state_group_id": np.array(["only"], dtype=object)},
    )
    out_single = utils_mod.agentic_reward_norm(
        single_batch,
        cfg_mod.RewardNormalizationConfig(
            grouping="state_group_id", norm_mean_type=None, norm_std_type="batch"
        ),
    ).tolist()
    assert out_single == [0.0]


# ---------------------------------------------------------------------------
# 2. P1-6 + P2-7a: base_worker.py backward_steps & load_states_partial
# ---------------------------------------------------------------------------


def test_p1_6_dynamic_batching_backward_steps_uses_actual_optimizer_steps(monkeypatch):
    _, _, base_worker_mod, _ = _load_base_worker_and_pg_worker(monkeypatch)

    # Dynamic batching packs 12 samples into 3 microbatches; with ga_steps=2 and ppo_epochs=2,
    # actual_optimizer_steps = ceil(3/2) * 2 = 4 (NOT 12 * 2 // 2 = 12!).
    def fake_dyn_iter(data, epochs, ga_steps=1):
        num_mbs = int(data.meta_info["num_micro_batchs"])
        for _ in range(epochs):
            for i in range(0, num_mbs, ga_steps):
                yield SimpleNamespace(meta_info={"num_micro_batchs": min(ga_steps, num_mbs - i)})

    monkeypatch.setattr(base_worker_mod, "make_mini_batch_iter_for_dynamic_batching", fake_dyn_iter)

    def _make_worker(use_dynamic: bool, one_step: bool = False, ppo_epochs: int = 2):
        worker = base_worker_mod.ActorWorker.__new__(base_worker_mod.ActorWorker)
        worker.worker_name = "actor_train-0"
        worker.cluster_name = "actor_train"
        worker.logger = _FakeLogger()
        worker._logprobs_cache = {}
        worker.worker_config = SimpleNamespace(
            use_dynamic_batching_in_train=use_dynamic,
            use_sequence_packing=False,
            training_args=SimpleNamespace(per_device_train_batch_size=1, gradient_accumulation_steps=2),
        )
        worker.pipeline_config = SimpleNamespace(
            ppo_epochs=ppo_epochs,
            seed=7,
            one_optimizer_step_per_rollout=one_step,
        )
        worker.strategy = SimpleNamespace(scheduler=SimpleNamespace(get_last_lr=lambda: [1e-5]))
        worker._run_strategy_train_step = lambda mb: {
            "actor/pg_loss@sum": 2.0,
            "actor/total_loss@sum": 4.0,
            "actor/kl_loss@sum": 0.5,
            "actor/ratio_mean@sum": 1.0,
        }
        return worker

    class _FakeBatch:
        def __init__(self, bsz: int, num_mbs: int):
            self.batch = SimpleNamespace(batch_size=[bsz])
            self.meta_info = {"global_step": 1, "num_micro_batchs": num_mbs, "is_offload_states": False}

        def to(self, device):
            return self

        def make_iterator(self, mini_batch_size, epochs, seed, dataloader_kwargs):
            for _ in range(epochs):
                for _ in range(self.batch.batch_size[0] // mini_batch_size):
                    yield SimpleNamespace()

    # Dynamic batching with one_step=False: backward_steps == 4, @sum metrics divided by 4.
    w_dyn = _make_worker(use_dynamic=True, one_step=False, ppo_epochs=2)
    out = w_dyn.train_step(_FakeBatch(bsz=12, num_mbs=3))
    m = out.meta_info["metrics"]
    assert m["actor/backward_steps"] == 4
    assert m["actor/pg_loss@sum"] == pytest.approx(2.0)
    assert m["actor/total_loss@sum"] == pytest.approx(4.0)
    assert m["actor/kl_loss@sum"] == pytest.approx(0.5)
    assert m["actor/ratio_mean@sum"] == pytest.approx(1.0)

    # Zero actual steps under dynamic batching preserves backward_steps > 0 guard (no ZeroDivisionError).
    out_zero = w_dyn.train_step(_FakeBatch(bsz=12, num_mbs=0))
    assert out_zero.meta_info["metrics"]["actor/backward_steps"] == 0

    # Non-dynamic batching continues to compute batch_size * ppo_epochs // backward_batch_size = 12.
    w_static = _make_worker(use_dynamic=False, one_step=False, ppo_epochs=2)
    out_static = w_static.train_step(_FakeBatch(bsz=12, num_mbs=0))
    assert out_static.meta_info["metrics"]["actor/backward_steps"] == 12
    assert out_static.meta_info["metrics"]["actor/pg_loss@sum"] == pytest.approx(2.0)


def test_p2_7a_infer_worker_load_states_partial_reads_boolean_attr(monkeypatch):
    _, _, base_worker_mod, _ = _load_base_worker_and_pg_worker(monkeypatch)

    class _FakeStrategy:
        def __init__(self, in_gpu: bool):
            self.is_model_in_gpu = in_gpu  # plain bool attribute, NOT callable
            self.load_calls = 0

        async def load_states(self):
            self.load_calls += 1
            self.is_model_in_gpu = True

    worker = base_worker_mod.InferWorker.__new__(base_worker_mod.InferWorker)
    worker.rank = 0
    worker.rank_info = SimpleNamespace(dp_rank=0, tp_rank=0)
    worker.logger = _FakeLogger()
    worker.strategy = _FakeStrategy(in_gpu=False)

    # Must succeed without TypeError: 'bool' object is not callable
    asyncio.run(worker.load_states_partial(target_dp_ranks=[0]))
    assert worker.strategy.load_calls == 1
    assert worker.strategy.is_model_in_gpu is True

    # Precondition failure when already loaded
    with pytest.raises(AssertionError, match="is_model_in_gpu=True"):
        asyncio.run(worker.load_states_partial(target_dp_ranks=[0]))

    # Non-target dp_rank skips cleanly
    asyncio.run(worker.load_states_partial(target_dp_ranks=[1]))
    assert worker.strategy.load_calls == 1


# ---------------------------------------------------------------------------
# 3. P2-7b: agentic_actor_pg_worker per-row episode_scores alignment
# ---------------------------------------------------------------------------


def test_p2_7b_pg_worker_aligns_episode_scores_with_duplicate_traj_ids(monkeypatch):
    fake_torch, _, _, pg_worker_mod = _load_base_worker_and_pg_worker(monkeypatch)

    worker = pg_worker_mod.ActorWorker.__new__(pg_worker_mod.ActorWorker)
    worker.logger = _FakeLogger()
    worker._pg_config_cache = {}
    worker._topr_sample_logged = False
    worker._cached_metrics = {}
    worker.pipeline_config = SimpleNamespace(
        loss_agg_mode="token-mean",
        actor_train=SimpleNamespace(topr_positive_weight=1.0, topr_negative_weight=1.0),
    )

    # 3 rows with duplicate traj_id ["A", "A", "B"] (e.g. step mode or adjust_batch copy).
    # get_episode_scores(data) would have returned shape (2,), crashing expand_as((3, 4))!
    data = _FakeDataProto.from_dict(
        tensors={"input_ids": fake_torch.zeros((3, 5), dtype="int64")},
        non_tensors={
            "traj_id": np.array(["A", "A", "B"], dtype=object),
            "episode_scores": np.array([1.0, 1.0, -0.5], dtype=object),
        },
    )

    ratio = fake_torch.tensor(
        [[1.5, 1.5, 1.5, 1.5], [2.0, 2.0, 2.0, 2.0], [1.5, 0.5, 1.5, 0.5]],
        dtype="float32",
    )
    log_probs = fake_torch.tensor(
        [[-1.0, -1.0, -1.0, -1.0], [-2.0, -2.0, -2.0, -2.0], [-1.0, -1.0, -1.0, -1.0]],
        dtype="float32",
    )
    old_log_probs = log_probs.clone()
    advantages = fake_torch.ones((3, 4), dtype="float32")
    response_mask = fake_torch.tensor(
        [[0, 1, 1, 0], [0, 1, 1, 0], [0, 1, 1, 0]],
        dtype="int64",
    )

    # _compute_topr_loss must handle 3 rows without shape error
    topr_loss = worker._compute_topr_loss(ratio, log_probs, old_log_probs, advantages, data)
    assert topr_loss.shape == (3, 4)
    assert worker._cached_metrics["topr_positive_samples"] == 2.0
    assert worker._cached_metrics["topr_negative_samples"] == 1.0
    # Rows 0 & 1 are positive (SFT: -adv * log_probs = +1.0, +2.0);
    # Row 2 is negative (TIS: -clamp(ratio, 0, 1) * adv * log_probs = [1.0, 0.5, 1.0, 0.5]).
    assert topr_loss[0].tolist() == pytest.approx([1.0, 1.0, 1.0, 1.0])
    assert topr_loss[1].tolist() == pytest.approx([2.0, 2.0, 2.0, 2.0])
    assert topr_loss[2].tolist() == pytest.approx([1.0, 0.5, 1.0, 0.5])

    # _get_pg_metrics must also handle duplicate traj_ids cleanly for both topr and ppo variants
    worker._cached_metrics.update(
        {
            "pg_variant": "topr",
            "ratio": ratio,
            "response_mask": response_mask,
            "original_pg_loss": fake_torch.tensor(1.0),
            "kl_loss": fake_torch.tensor(0.1),
            "total_loss": fake_torch.tensor(1.1),
            "approxkl": fake_torch.zeros((3, 4)),
            "policykl": fake_torch.zeros((3, 4)),
        }
    )
    metrics_topr = worker._get_pg_metrics(
        data,
        batch_num_tokens={"response_mask": 6},
        global_valid_samples={"response_mask": 3},
    )
    assert metrics_topr["actor/topr_positive_samples@sum"] == 2.0
    assert metrics_topr["actor/topr_negative_samples@sum"] == 1.0
    assert metrics_topr["actor/topr_positive_loss"] == pytest.approx(1.5, rel=1e-5)
    assert metrics_topr["actor/topr_negative_loss"] == pytest.approx(0.75, rel=1e-5)

    worker._cached_metrics.update(
        {
            "pg_variant": "ppo",
            "ppo_ratio_high_clipfrac": 0.1,
            "ppo_ratio_low_clipfrac": 0.0,
            "ppo_ratio_clipfrac": 0.1,
        }
    )
    metrics_ppo = worker._get_pg_metrics(
        data,
        batch_num_tokens={"response_mask": 6},
        global_valid_samples={"response_mask": 3},
    )
    assert "actor/ppo_ratio_clipfrac@sum" in metrics_ppo


# ---------------------------------------------------------------------------
# 4. P2-6 + P2-7c: functionals.py agg_loss & expand_to_token_level
# ---------------------------------------------------------------------------


def test_p2_6_agg_loss_token_mean_masks_and_guards_zero_tokens(monkeypatch):
    fake_torch, _, functionals_mod, _ = _load_functionals_and_agentic_utils(monkeypatch)

    # Large non-zero values at loss_mask == 0 positions MUST be masked out!
    loss_mat = fake_torch.tensor(
        [[100.0, 2.0, 4.0, 999.0], [500.0, 6.0, 8.0, -777.0]],
        dtype="float32",
    )
    loss_mask = fake_torch.tensor(
        [[0, 1, 1, 0], [0, 1, 1, 0]],
        dtype="int64",
    )

    # Default batch_num_tokens (sum of mask = 4): (2 + 4 + 6 + 8) / 4 = 5.0
    val_default = functionals_mod.agg_loss(loss_mat, loss_mask, loss_agg_mode="token-mean").item()
    assert val_default == pytest.approx(5.0, rel=1e-5)

    # With explicit batch_num_tokens and per-row weights [1.0, 2.0]:
    # (1*(2+4) + 2*(6+8)) / 4 = 34 / 4 = 8.5
    weights = fake_torch.tensor([1.0, 2.0], dtype="float32")
    val_weighted = functionals_mod.agg_loss(
        loss_mat, loss_mask, loss_agg_mode="token-mean", batch_num_tokens=4, weights=weights
    ).item()
    assert val_weighted == pytest.approx(8.5, rel=1e-5)

    # Zero valid tokens (all-zero mask, batch_num_tokens=0): MUST return 0.0 (NOT NaN!)
    zero_mask = fake_torch.zeros((2, 4), dtype="int64")
    val_zero_auto = functionals_mod.agg_loss(loss_mat, zero_mask, loss_agg_mode="token-mean").item()
    assert val_zero_auto == 0.0 and not math.isnan(val_zero_auto)

    val_zero_explicit = functionals_mod.agg_loss(
        loss_mat, zero_mask, loss_agg_mode="token-mean", batch_num_tokens=0
    ).item()
    assert val_zero_explicit == 0.0 and not math.isnan(val_zero_explicit)


def test_p2_7c_expand_to_token_level_places_reward_at_last_response_mask_token(monkeypatch):
    fake_torch, _, functionals_mod, utils_mod = _load_functionals_and_agentic_utils(monkeypatch)

    # Row 0: multi-turn traj ending on trailing observation/prompt tokens (idx 8 has attention_mask=1, response_mask=0).
    #        Last response_mask == 1 is full index 7 -> shifted index 6.
    # Row 1: normal traj ending on assistant token (full index 4 -> shifted index 3 == eos_mask_idx).
    # Row 2: empty response (all-zero response_mask) -> falls back to eos_mask_idx (full index 3 -> shifted index 2).
    attention_mask = fake_torch.tensor(
        [
            [1, 1, 1, 1, 1, 1, 1, 1, 1, 0],
            [1, 1, 1, 1, 1, 0, 0, 0, 0, 0],
            [1, 1, 1, 1, 0, 0, 0, 0, 0, 0],
        ],
        dtype="int64",
    )
    position_ids = fake_torch.tensor(
        [
            [0, 1, 2, 3, 4, 5, 6, 7, 8, 0],
            [0, 1, 2, 3, 4, 0, 0, 0, 0, 0],
            [0, 1, 2, 3, 0, 0, 0, 0, 0, 0],
        ],
        dtype="int64",
    )
    response_mask = fake_torch.tensor(
        [
            [0, 0, 1, 1, 0, 0, 1, 1, 0, 0],
            [0, 0, 1, 1, 1, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        ],
        dtype="int64",
    )
    rewards = fake_torch.tensor([2.5, -1.5, 4.0], dtype="float32")

    data = _FakeDataProto.from_dict(
        tensors={
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "response_mask": response_mask,
            "response_level_rewards": rewards,
        }
    )

    tlr = functionals_mod.expand_to_token_level(data)
    assert tlr.shape == (3, 9)

    # Row 0: placed at shifted index 6 (full index 7, where response_mask == 1), NOT shifted index 7!
    assert tlr[0].tolist() == pytest.approx([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.5, 0.0, 0.0])
    # Row 1: placed at shifted index 3 (full index 4)
    assert tlr[1].tolist() == pytest.approx([0.0, 0.0, 0.0, -1.5, 0.0, 0.0, 0.0, 0.0, 0.0])
    # Row 2: zero ones in response_mask -> fallback to eos_mask_idx (full index 3 -> shifted index 2)
    assert tlr[2].tolist() == pytest.approx([0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    # End-to-end check with agentic_compute_advantage: Row 0's reward MUST NOT be zeroed out by
    # `token_level_rewards * response_mask` and MUST propagate to all earlier assistant turns!
    data.batch["token_level_rewards"] = tlr
    out = utils_mod.agentic_compute_advantage(
        data=data,
        gamma=1.0,
        lambd=1.0,
        adv_estimator="grpo",
    )
    row0_adv = out.batch["advantages"][0].tolist()
    # Shifted response_mask for row 0 is [0, 1, 1, 0, 0, 1, 1, 0, 0]
    assert row0_adv == pytest.approx([0.0, 2.5, 2.5, 0.0, 0.0, 2.5, 2.5, 0.0, 0.0])

    # Missing response_mask falls back cleanly to eos_mask_idx (full index 8 -> shifted index 7)
    data_no_rm = _FakeDataProto.from_dict(
        tensors={
            "attention_mask": attention_mask[:1],
            "position_ids": position_ids[:1],
            "response_level_rewards": rewards[:1],
        }
    )
    tlr_no_rm = functionals_mod.expand_to_token_level(data_no_rm)
    assert tlr_no_rm[0].tolist() == pytest.approx([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.5, 0.0])

    # 3D position_ids (Qwen2VL) with trailing prompt tokens also places reward at last response_mask == 1
    pos_3d = fake_torch.stack([position_ids[:1], position_ids[:1], position_ids[:1]], dim=1)
    data_3d = _FakeDataProto.from_dict(
        tensors={
            "attention_mask": attention_mask[:1],
            "position_ids": pos_3d,
            "response_mask": response_mask[:1],
            "response_level_rewards": rewards[:1],
        }
    )
    tlr_3d = functionals_mod.expand_to_token_level(data_3d)
    assert tlr_3d[0].tolist() == pytest.approx([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.5, 0.0, 0.0])


# ---------------------------------------------------------------------------
# 5. P1-8: EnvironmentWorker.run_rollout_loop aborts & tears down siblings on error
# ---------------------------------------------------------------------------


def test_p1_8_environment_worker_aborts_and_tears_down_siblings_on_error(monkeypatch):
    env_worker_mod = _load_environment_worker_module(monkeypatch)

    worker = env_worker_mod.EnvironmentWorker.__new__(env_worker_mod.EnvironmentWorker)
    worker.rank = 0
    worker.logger = _FakeLogger()
    worker._lifecycle_lock = threading.Lock()
    worker._rollout_loop_started = False
    worker._rollout_loop_finished = False

    proxy_unblocked = threading.Event()
    bridge_unblocked = threading.Event()
    calls: list[tuple[int, str]] = []

    class _CrashingEnvManager:
        def __init__(self):
            self.running = True
            self.agent_runner = SimpleNamespace(teardown=self._teardown)

        def run_rollout_loop(self, data_proto):
            time.sleep(0.05)
            raise RuntimeError("fatal rollout crash")

        def abort_active_requests(self):
            calls.append((0, "abort"))
            # Secondary failure during cleanup MUST be suppressed so siblings still get cleaned up!
            raise RuntimeError("secondary abort error")

        def _teardown(self):
            calls.append((0, "teardown"))
            raise RuntimeError("secondary teardown error")

    class _ProxyBlockedEnvManager:
        def __init__(self):
            self.running = True
            self.agent_runner = SimpleNamespace(teardown=self._teardown)

        def run_rollout_loop(self, data_proto):
            # Simulates a thread blocked in vLLM proxy generation; only unblocks on abort_active_requests().
            if not proxy_unblocked.wait(timeout=10.0):
                raise TimeoutError("proxy sibling hung!")

        def abort_active_requests(self):
            calls.append((1, "abort"))
            proxy_unblocked.set()

        def _teardown(self):
            calls.append((1, "teardown"))

    class _BridgeBlockedEnvManager:
        def __init__(self):
            self.running = True
            self.agent_runner = SimpleNamespace(teardown=self._teardown)

        def run_rollout_loop(self, data_proto):
            # Simulates a thread blocked in a dead bridge HTTP read; only unblocks on agent_runner.teardown().
            if not bridge_unblocked.wait(timeout=10.0):
                raise TimeoutError("bridge sibling hung!")

        def abort_active_requests(self):
            calls.append((2, "abort"))

        def _teardown(self):
            calls.append((2, "teardown"))
            bridge_unblocked.set()

    # Also test a proxy_executor thread waiting on bridge_unblocked so proxy_executor.shutdown(wait=True)
    # is proven to finish promptly instead of hanging.
    proxy_executor = ThreadPoolExecutor(max_workers=2)
    proxy_future = proxy_executor.submit(lambda: bridge_unblocked.wait(timeout=10.0))
    worker._proxy_executor = proxy_executor

    mgr0 = _CrashingEnvManager()
    mgr1 = _ProxyBlockedEnvManager()
    mgr2 = _BridgeBlockedEnvManager()
    worker.env_managers = {0: mgr0, 1: mgr1, 2: mgr2}

    start = time.monotonic()
    with pytest.raises(RuntimeError, match="fatal rollout crash"):
        asyncio.run(worker.run_rollout_loop(seed=42))
    elapsed = time.monotonic() - start

    # Must unblock promptly (well below the 10s simulated hang timeout)
    assert elapsed < 3.0
    assert proxy_unblocked.is_set()
    assert bridge_unblocked.is_set()
    assert proxy_future.done() and proxy_future.result() is True

    # Every manager had running=False, abort_active_requests(), and agent_runner.teardown() invoked
    assert mgr0.running is False
    assert mgr1.running is False
    assert mgr2.running is False
    assert set(calls) == {
        (0, "abort"),
        (0, "teardown"),
        (1, "abort"),
        (1, "teardown"),
        (2, "abort"),
        (2, "teardown"),
    }
    assert worker._rollout_loop_finished is True
    assert worker._proxy_executor is None


# ---------------------------------------------------------------------------
# 6. Codex H3 + DSH #3: EnvironmentWorker Pass-1 abort fan-out before Pass-2 bounded concurrent teardown
# ---------------------------------------------------------------------------


def test_h3_environment_worker_pass1_aborts_all_siblings_and_bounds_hanging_teardown(monkeypatch):
    env_worker_mod = _load_environment_worker_module(monkeypatch)

    worker = env_worker_mod.EnvironmentWorker.__new__(env_worker_mod.EnvironmentWorker)
    worker.rank = 0
    worker.logger = _FakeLogger()
    worker._lifecycle_lock = threading.Lock()
    worker._rollout_loop_started = False
    worker._rollout_loop_finished = False
    worker._proxy_executor = None
    worker._cleanup_teardown_timeout_s = 0.25

    events: list[tuple[int, str]] = []
    events_lock = threading.Lock()
    teardown_0_entered = threading.Event()
    teardown_0_never_releases = threading.Event()
    sibling1_unblocked = threading.Event()
    sibling2_unblocked = threading.Event()

    def _record(eid: int, kind: str) -> None:
        with events_lock:
            events.append((eid, kind))

    class _HangingTeardownCrashManager:
        def __init__(self):
            self.running = True
            self.agent_runner = SimpleNamespace(teardown=self._teardown)

        def run_rollout_loop(self, data_proto):
            time.sleep(0.03)
            raise RuntimeError("boom-h3")

        def abort_active_requests(self):
            _record(0, "abort")

        def _teardown(self):
            _record(0, "teardown_start")
            teardown_0_entered.set()
            # Simulates a misbehaving / deadlocked custom teardown that never returns!
            teardown_0_never_releases.wait(timeout=30.0)

    class _AbortSiblingManager:
        def __init__(self):
            self.running = True
            self.agent_runner = SimpleNamespace(teardown=self._teardown)

        def run_rollout_loop(self, data_proto):
            if not sibling1_unblocked.wait(timeout=10.0):
                raise TimeoutError("sibling 1 hung")

        def abort_active_requests(self):
            _record(1, "abort")
            sibling1_unblocked.set()

        def _teardown(self):
            _record(1, "teardown")

    class _TeardownSiblingManager:
        def __init__(self):
            self.running = True
            self.agent_runner = SimpleNamespace(teardown=self._teardown)

        def run_rollout_loop(self, data_proto):
            if not sibling2_unblocked.wait(timeout=10.0):
                raise TimeoutError("sibling 2 hung")

        def abort_active_requests(self):
            _record(2, "abort")

        def _teardown(self):
            _record(2, "teardown")
            sibling2_unblocked.set()

    worker.env_managers = {
        0: _HangingTeardownCrashManager(),
        1: _AbortSiblingManager(),
        2: _TeardownSiblingManager(),
    }

    t0 = time.monotonic()
    with pytest.raises(RuntimeError, match="boom-h3"):
        asyncio.run(worker.run_rollout_loop(seed=7))
    elapsed = time.monotonic() - t0

    # Must NOT hang on env_id=0's wedged teardown (bounded by _cleanup_teardown_timeout_s=0.25s)!
    assert elapsed < 1.5, f"cleanup hung for {elapsed:.2f}s despite bounded teardown timeout"
    assert teardown_0_entered.is_set()
    assert sibling1_unblocked.is_set()
    assert sibling2_unblocked.is_set()

    # Pass 1 invariant: ALL three aborts happened strictly BEFORE ANY teardown started!
    abort_indices = [idx for idx, (_, kind) in enumerate(events) if kind == "abort"]
    teardown_indices = [idx for idx, (_, kind) in enumerate(events) if kind.startswith("teardown")]
    assert len(abort_indices) == 3
    assert len(teardown_indices) == 3
    assert max(abort_indices) < min(teardown_indices), f"expected all aborts before teardowns: {events}"
    # Release background daemon thread cleanly
    teardown_0_never_releases.set()


# ---------------------------------------------------------------------------
# 7. DSH Minor #1: NaN-safe masked_sum/masked_mean + filtered batch_num_tokens
# ---------------------------------------------------------------------------


def test_dsh_minor1_masked_sum_mean_and_agg_loss_nan_inf_safe(monkeypatch):
    fake_torch, _, functionals_mod, _ = _load_functionals_and_agentic_utils(monkeypatch)

    # Masked-out positions contain NaN, +Inf, -Inf; active positions have finite values.
    values = fake_torch.tensor(
        [
            [float("nan"), 2.0, float("inf"), 4.0],
            [float("-inf"), 6.0, float("nan"), 8.0],
        ],
        dtype="float32",
    )
    mask = fake_torch.tensor(
        [
            [0, 1, 0, 1],
            [0, 1, 0, 1],
        ],
        dtype="int64",
    )

    # masked_sum (global and per-dim) MUST ignore masked-out NaN/Inf!
    assert functionals_mod.masked_sum(values, mask).item() == pytest.approx(20.0, rel=1e-5)
    assert functionals_mod.masked_sum(values, mask, dim=-1).tolist() == pytest.approx([6.0, 14.0], rel=1e-5)

    # masked_mean (global and per-dim) MUST ignore masked-out NaN/Inf!
    assert functionals_mod.masked_mean(values, mask).item() == pytest.approx(5.0, rel=1e-5)
    assert functionals_mod.masked_mean(values, mask, dim=-1).tolist() == pytest.approx([3.0, 7.0], rel=1e-5)

    # Non-binary float mask weights are preserved while masked-out NaN/Inf stay exact 0.0!
    float_mask = fake_torch.tensor(
        [
            [0.0, 0.5, 0.0, 2.0],
            [0.0, 1.0, 0.0, 0.25],
        ],
        dtype="float32",
    )
    # Row 0: 0.5*2 + 2.0*4 = 9.0; Row 1: 1.0*6 + 0.25*8 = 8.0 -> total 17.0
    assert functionals_mod.masked_sum(values, float_mask).item() == pytest.approx(17.0, rel=1e-5)
    assert functionals_mod.masked_sum(values, float_mask, dim=-1).tolist() == pytest.approx([9.0, 8.0], rel=1e-5)

    # All four agg_loss modes stay finite with NaN/Inf at masked-out positions!
    for mode in ("token-mean", "seq-mean-token-sum", "seq-mean-token-mean", "seq-mean-token-sum-norm"):
        out = functionals_mod.agg_loss(values, mask, loss_agg_mode=mode).item()
        assert math.isfinite(out), f"agg_loss({mode}) produced non-finite {out}"
    assert functionals_mod.agg_loss(values, mask, loss_agg_mode="token-mean").item() == pytest.approx(5.0, rel=1e-5)
    assert functionals_mod.agg_loss(values, mask, loss_agg_mode="seq-mean-token-sum").item() == pytest.approx(10.0, rel=1e-5)
    assert functionals_mod.agg_loss(values, mask, loss_agg_mode="seq-mean-token-mean").item() == pytest.approx(5.0, rel=1e-5)

    # All-zero mask with NaN/Inf everywhere -> exact 0.0 (never NaN!)
    zero_mask = fake_torch.zeros((2, 4), dtype="int64")
    all_bad = fake_torch.tensor(
        [[float("nan"), float("inf"), float("-inf"), float("nan")]] * 2,
        dtype="float32",
    )
    assert functionals_mod.masked_sum(all_bad, zero_mask).item() == 0.0
    assert functionals_mod.masked_sum(all_bad, zero_mask, dim=-1).tolist() == [0.0, 0.0]
    assert functionals_mod.masked_mean(all_bad, zero_mask).item() == 0.0
    assert functionals_mod.masked_mean(all_bad, zero_mask, dim=-1).tolist() == [0.0, 0.0]
    for mode in ("token-mean", "seq-mean-token-sum", "seq-mean-token-mean", "seq-mean-token-sum-norm"):
        out = functionals_mod.agg_loss(all_bad, zero_mask, loss_agg_mode=mode).item()
        assert out == 0.0 and not math.isnan(out)


def test_codex_r2_2_environment_worker_local_interrupt_before_blocking_abort_and_bounded_shutdown(monkeypatch):
    env_worker_mod = _load_environment_worker_module(monkeypatch)

    worker = env_worker_mod.EnvironmentWorker.__new__(env_worker_mod.EnvironmentWorker)
    worker.rank = 0
    worker.logger = _FakeLogger()
    worker._lifecycle_lock = threading.Lock()
    worker._rollout_loop_started = False
    worker._rollout_loop_finished = False
    worker._cleanup_teardown_timeout_s = 0.2

    events: list[tuple[int, str]] = []
    events_lock = threading.Lock()
    release_wedged = threading.Event()
    sibling1_local_unblocked = threading.Event()

    def _record(eid: int, kind: str) -> None:
        with events_lock:
            events.append((eid, kind))

    class _WedgedAbortCrashManager:
        def __init__(self):
            self.running = True
            self.agent_runner = SimpleNamespace(
                interrupt=lambda: _record(0, "local_interrupt"),
                teardown=lambda: _record(0, "teardown"),
            )

        def run_rollout_loop(self, data_proto):
            time.sleep(0.02)
            raise RuntimeError("boom-r2-2")

        def abort_active_requests(self):
            _record(0, "remote_abort_start")
            # Simulates router.py:539 ray.get() hanging with no timeout!
            release_wedged.wait(timeout=30.0)

    class _SiblingManager:
        def __init__(self):
            self.running = True
            self.agent_runner = SimpleNamespace(
                interrupt=self._interrupt,
                teardown=lambda: _record(1, "teardown"),
            )

        def _interrupt(self):
            _record(1, "local_interrupt")
            sibling1_local_unblocked.set()

        def run_rollout_loop(self, data_proto):
            # Simulates a stuck task in pool that never finishes even after interrupt
            release_wedged.wait(timeout=30.0)

        def abort_active_requests(self):
            _record(1, "remote_abort")

    proxy_exec = ThreadPoolExecutor(max_workers=1)
    proxy_exec.submit(lambda: release_wedged.wait(timeout=30.0))
    worker._proxy_executor = proxy_exec
    worker.env_managers = {0: _WedgedAbortCrashManager(), 1: _SiblingManager()}

    t0 = time.monotonic()
    with pytest.raises(RuntimeError, match="boom-r2-2"):
        asyncio.run(worker.run_rollout_loop(seed=9))
    elapsed = time.monotonic() - t0

    # Must complete within bounded timeouts (4 bounded phases * 0.2s << 30s!)
    assert elapsed < 2.0, f"fatal cleanup hung for {elapsed:.2f}s"
    assert sibling1_local_unblocked.is_set()
    # ALL local interrupts happened strictly BEFORE any remote abort started!
    local_indices = [i for i, (_, k) in enumerate(events) if k == "local_interrupt"]
    remote_indices = [i for i, (_, k) in enumerate(events) if k.startswith("remote_abort")]
    assert len(local_indices) == 2
    assert len(remote_indices) == 2
    assert max(local_indices) < min(remote_indices), f"expected local interrupts before remote aborts: {events}"
    release_wedged.set()


def test_codex_r2_3_pg_worker_preserves_uniform_global_denominator_across_microbatches(monkeypatch):
    fake_torch, _, _, pg_worker_mod = _load_base_worker_and_pg_worker(monkeypatch)

    worker = pg_worker_mod.ActorWorker.__new__(pg_worker_mod.ActorWorker)
    worker.logger = _FakeLogger()
    worker._pg_config_cache = {}
    worker._cached_metrics = {}
    worker.pipeline_config = SimpleNamespace(
        enable_old_logprobs_recompute=False,
        train_infer_correction=SimpleNamespace(is_weight=SimpleNamespace(enabled=False)),
        ratio_type="token",
        loss_agg_mode="token-mean",
        pg_clip=0.2,
        pg_clip_low=0.2,
        pg_clip_high=0.2,
        use_pg_clip_range=False,
        dual_clip_loss=False,
        use_kl_loss=False,
        kl_loss_coef=0.0,
        entropy_loss_coef=0.0,
        actor_train=SimpleNamespace(pg_variant="vanilla"),
    )

    # Global batch has 2 microbatches with 2 active tokens each (4 global tokens total, 2 global samples).
    # Per-token vanilla loss = +2.0 on every active token; masked positions have NaN/Inf.
    log_probs = fake_torch.tensor([[float("nan"), -2.0, -2.0, float("inf")]], dtype="float32")
    old_log_probs = fake_torch.tensor([[0.0, -2.0, -2.0, 0.0]], dtype="float32")
    ref_log_probs = old_log_probs.clone()
    advantages = fake_torch.ones((1, 4), dtype="float32")
    raw_rm = fake_torch.tensor([[0, 0, 1, 1, 0]], dtype="int64")

    worker.strategy = SimpleNamespace(
        op_compute_log_probs=lambda logits, input_ids, attention_mask: log_probs,
    )
    worker.get_old_log_probs_with_cache = lambda data, lp: old_log_probs

    orig_bnt = {"response_mask": fake_torch.tensor(4, dtype="int64")}
    orig_gvs = {"response_mask": fake_torch.tensor(2, dtype="int64")}
    data = _FakeDataProto.from_dict(
        tensors={
            "input_ids": fake_torch.zeros((1, 5), dtype="int64"),
            "response_mask": raw_rm,
            "ref_log_probs": ref_log_probs,
            "advantages": advantages,
        },
        non_tensors={"episode_scores": np.array([1.0], dtype=object)},
        meta_info={
            "batch_num_tokens": orig_bnt,
            "global_valid_samples": orig_gvs,
        },
    )

    # Microbatch 0 filters 1 of 2 tokens (keeps 1 token -> sum = 2.0);
    # Microbatch 1 filters 0 of 2 tokens (keeps 2 tokens -> sum = 4.0).
    # Both MUST divide by the SAME global denominator 4 -> 0.5 and 1.0 (exact 1:2 ratio, zero skew!).
    filter_mb0 = fake_torch.tensor([[1, 1, 0, 1]], dtype="int64")
    monkeypatch.setattr(
        pg_worker_mod,
        "compute_train_infer_correction",
        lambda **kw: (fake_torch.ones((1, 4), dtype="float32"), filter_mb0, {}),
    )
    loss_mb0, metrics_mb0 = worker.loss_func(data, output_tensor=fake_torch.zeros((1, 5, 2)))
    assert loss_mb0.item() == pytest.approx(2.0 / 4.0, rel=1e-5)
    assert math.isfinite(metrics_mb0["actor/ratio_max@max"])
    assert math.isfinite(metrics_mb0["actor/ratio_min@min"])

    filter_mb1 = fake_torch.ones((1, 4), dtype="int64")
    monkeypatch.setattr(
        pg_worker_mod,
        "compute_train_infer_correction",
        lambda **kw: (fake_torch.ones((1, 4), dtype="float32"), filter_mb1, {}),
    )
    loss_mb1, _ = worker.loss_func(data, output_tensor=fake_torch.zeros((1, 5, 2)))
    assert loss_mb1.item() == pytest.approx(4.0 / 4.0, rel=1e-5)
    # Exact 1:2 microbatch weight ratio (previous per-microbatch subtraction gave 2/3 vs 4/4 = 2:3!)
    assert (loss_mb0.item() / loss_mb1.item()) == pytest.approx(0.5, rel=1e-5)
    assert orig_bnt["response_mask"].item() == 4
    assert orig_gvs["response_mask"].item() == 2

    # All tokens filtered -> exact 0.0 (never NaN!)
    monkeypatch.setattr(
        pg_worker_mod,
        "compute_train_infer_correction",
        lambda **kw: (fake_torch.ones((1, 4), dtype="float32"), fake_torch.zeros((1, 4), dtype="int64"), {}),
    )
    loss_zero, _ = worker.loss_func(data, output_tensor=fake_torch.zeros((1, 5, 2)))
    assert loss_zero.item() == 0.0 and not math.isnan(loss_zero.item())
