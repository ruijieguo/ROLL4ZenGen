"""Unit tests for float/int async_generation_ratio handling in rollout_scheduler.GroupQueue."""
from __future__ import annotations

import importlib
import importlib.util
import sys
import types
from pathlib import Path

import pytest


ROLL_ROOT = Path(__file__).resolve().parents[3]


def _make_stub_module(name: str, **attrs) -> types.ModuleType:
    mod = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(mod, key, value)
    return mod


def _has_real_deps() -> bool:
    for name in ("ray", "torch", "tensordict"):
        try:
            if importlib.util.find_spec(name) is None:
                return False
        except (ImportError, ValueError):
            return False
    return True


def _load_rollout_scheduler(monkeypatch):
    if _has_real_deps():
        if str(ROLL_ROOT) not in sys.path:
            sys.path.insert(0, str(ROLL_ROOT))
        return importlib.import_module("roll.distributed.scheduler.rollout_scheduler")

    def _remote_decorator(*args, **kwargs):
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]

        def _wrap(obj):
            return obj

        return _wrap

    fake_ray = _make_stub_module("ray", remote=_remote_decorator)
    fake_ray_util = _make_stub_module("ray.util")
    fake_ray_sched = _make_stub_module(
        "ray.util.scheduling_strategies",
        NodeAffinitySchedulingStrategy=object,
    )
    fake_ray_private = _make_stub_module("ray._private", profiling=types.SimpleNamespace())
    fake_tqdm = _make_stub_module("tqdm", tqdm=object)

    class _DummyLogger:
        def info(self, *a, **kw):
            pass

        def warning(self, *a, **kw):
            pass

        def error(self, *a, **kw):
            pass

        def debug(self, *a, **kw):
            pass

    stubs = {
        "ray": fake_ray,
        "ray.util": fake_ray_util,
        "ray.util.scheduling_strategies": fake_ray_sched,
        "ray._private": fake_ray_private,
        "tqdm": fake_tqdm,
        "roll": _make_stub_module("roll"),
        "roll.distributed": _make_stub_module("roll.distributed"),
        "roll.distributed.executor": _make_stub_module("roll.distributed.executor"),
        "roll.distributed.executor.cluster": _make_stub_module(
            "roll.distributed.executor.cluster", Cluster=object
        ),
        "roll.distributed.scheduler": _make_stub_module("roll.distributed.scheduler"),
        "roll.distributed.scheduler.router": _make_stub_module(
            "roll.distributed.scheduler.router", RouterManager=object
        ),
        "roll.distributed.scheduler.protocol": _make_stub_module(
            "roll.distributed.scheduler.protocol", DataProto=object
        ),
        "roll.distributed.scheduler.rollout_mock_mixin": _make_stub_module(
            "roll.distributed.scheduler.rollout_mock_mixin", RolloutMockMixin=object
        ),
        "roll.pipeline": _make_stub_module("roll.pipeline"),
        "roll.pipeline.agentic": _make_stub_module("roll.pipeline.agentic"),
        "roll.pipeline.agentic.agentic_config": _make_stub_module(
            "roll.pipeline.agentic.agentic_config",
            EnvManagerConfig=object,
            EnvMonitorConfig=object,
        ),
        "roll.utils": _make_stub_module("roll.utils"),
        "roll.utils.functionals": _make_stub_module(
            "roll.utils.functionals", append_to_dict=lambda *a, **kw: None
        ),
        "roll.utils.import_utils": _make_stub_module(
            "roll.utils.import_utils", safe_import_class=lambda *a, **kw: object
        ),
        "roll.utils.logging": _make_stub_module(
            "roll.utils.logging", get_logger=lambda: _DummyLogger()
        ),
        "roll.utils.telemetry": _make_stub_module(
            "roll.utils.telemetry",
            attach_trace_context=lambda *a, **kw: None,
            extract_trace_context=lambda *a, **kw: None,
            inject_trace_context=lambda *a, **kw: None,
            get_tracer=lambda *a, **kw: None,
        ),
    }
    for mod_name, mod in stubs.items():
        monkeypatch.setitem(sys.modules, mod_name, mod)

    target_path = ROLL_ROOT / "roll" / "distributed" / "scheduler" / "rollout_scheduler.py"
    spec = importlib.util.spec_from_file_location("_test_rollout_scheduler_mod", target_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "_test_rollout_scheduler_mod", module)
    spec.loader.exec_module(module)
    return module


class _DummyProgressBar:
    def update(self, _n: int) -> None:
        pass


class _DummyFilter:
    def filter(self, **_kw) -> bool:
        return False


@pytest.mark.parametrize(
    "ratio,expected_groups",
    [
        (0, 1),
        (0.0, 1),
        (0.5, 2),
        (1, 2),
        (1.0, 2),
        (1.25, 3),
        (2.0, 3),
    ],
)
def test_group_queue_advance_step_handles_float_and_int_async_ratio(
    monkeypatch, ratio, expected_groups
):
    mod = _load_rollout_scheduler(monkeypatch)
    q = mod.GroupQueue(
        group_id=0,
        progress_bar=_DummyProgressBar(),
        group_size=2,
        group_size_redundancy=0,
        max_traj_per_env=1,
        async_generation_ratio=ratio,
        group_filter=_DummyFilter(),
    )
    q.advance_step(0)
    assert len(q.groups) == expected_groups
    assert q.current_step == 0


def test_group_queue_float_ratio_expires_outdated_groups(monkeypatch):
    mod = _load_rollout_scheduler(monkeypatch)
    q = mod.GroupQueue(
        group_id=0,
        progress_bar=_DummyProgressBar(),
        group_size=2,
        group_size_redundancy=0,
        max_traj_per_env=1,
        async_generation_ratio=0.5,
        group_filter=_DummyFilter(),
    )
    q.advance_step(0)
    assert len(q.groups) == 2
    # At step 1, step - create_step == 1 > 0.5, so step-0 groups expire and step-1 group is added
    q.advance_step(1)
    assert len(q.groups) == 1
    only_group = next(iter(q.groups.values()))
    assert only_group.create_step == 1


@pytest.mark.parametrize("bad_ratio", [-0.1, -1, float("nan"), float("inf"), float("-inf"), None, "1.0", True, False])
def test_group_queue_rejects_invalid_async_generation_ratio(monkeypatch, bad_ratio):
    mod = _load_rollout_scheduler(monkeypatch)
    with pytest.raises(ValueError, match="async_generation_ratio"):
        mod.GroupQueue(
            group_id=0,
            progress_bar=_DummyProgressBar(),
            group_size=2,
            group_size_redundancy=0,
            max_traj_per_env=1,
            async_generation_ratio=bad_ratio,
            group_filter=_DummyFilter(),
        )
