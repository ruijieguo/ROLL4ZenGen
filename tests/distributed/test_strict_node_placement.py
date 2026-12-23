import dataclasses
import importlib
import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

ROLL_ROOT = Path(__file__).resolve().parents[2]


def _make_stub_module(name: str, **attrs) -> types.ModuleType:
    mod = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(mod, key, value)
    return mod


def _has_real_deps() -> bool:
    try:
        import ray  # noqa: F401
        import torch  # noqa: F401
    except ImportError:
        return False
    return True


class _FakeRemoteFn:
    def __init__(self, name: str):
        self.name = name

    def options(self, **kwargs):
        return _FakeRemoteCall(self.name, kwargs)


class _FakeRemoteCall:
    def __init__(self, name: str, options: dict):
        self.name = name
        self.options = options

    def remote(self, *args, **kwargs):
        return SimpleNamespace(fn=self.name, options=self.options, args=args, kwargs=kwargs)


class _FakePG:
    def __init__(self, bundles, index: int):
        self.bundles = bundles
        self.index = index

    def ready(self):
        return SimpleNamespace(fn="pg_ready", index=self.index)


class _FakeRuntimeEnv:
    def __init__(self, env_vars=None):
        self.env_vars = dict(env_vars or {})


class _FakePlatform:
    ray_device_key = "GPU"
    device_control_env_var = "CUDA_VISIBLE_DEVICES"

    @staticmethod
    def update_env_vars_for_visible_devices(env_vars, gpu_ranks):
        env_vars["CUDA_VISIBLE_DEVICES"] = ",".join(str(rank) for rank in gpu_ranks)


def _load_target_modules(monkeypatch):
    if _has_real_deps():
        if str(ROLL_ROOT) not in sys.path:
            sys.path.insert(0, str(ROLL_ROOT))
        return SimpleNamespace(
            ray=importlib.import_module("ray"),
            rm_mod=importlib.import_module("roll.distributed.scheduler.resource_manager"),
            cluster_mod=importlib.import_module("roll.distributed.executor.cluster"),
            base_config_mod=importlib.import_module("roll.configs.base_config"),
            base_pipeline_mod=importlib.import_module("roll.pipeline.base_pipeline"),
            runtime_env_cls=importlib.import_module("ray.runtime_env").RuntimeEnv,
        )

    fake_ray_util = _make_stub_module("ray.util")
    fake_pg_mod = _make_stub_module("ray.util.placement_group", PlacementGroup=object)
    fake_sched_mod = _make_stub_module(
        "ray.util.scheduling_strategies",
        PlacementGroupSchedulingStrategy=lambda placement_group: SimpleNamespace(
            placement_group=placement_group
        ),
    )
    fake_runtime_env_mod = _make_stub_module("ray.runtime_env", RuntimeEnv=_FakeRuntimeEnv)
    fake_ray_private = _make_stub_module("ray._private")
    fake_async_compat = _make_stub_module(
        "ray._private.async_compat", has_async_methods=lambda cls: False
    )
    fake_ray_worker = _make_stub_module(
        "ray._private.worker",
        RemoteFunctionNoArgs=type(
            "RemoteFunctionNoArgs", (), {"__class_getitem__": classmethod(lambda cls, item: cls)}
        ),
    )
    fake_ray = _make_stub_module(
        "ray",
        util=fake_ray_util,
        runtime_env=fake_runtime_env_mod,
        nodes=lambda: [],
        available_resources=lambda: {},
        get=lambda items: items,
        get_runtime_context=lambda: SimpleNamespace(gcs_address="127.0.0.1:6379"),
        remote=lambda fn: fn,
    )
    fake_ray_util.placement_group = lambda bundles: _FakePG(bundles, 0)

    class _FakeLogger:
        def info(self, *args, **kwargs):
            pass

        def debug(self, *args, **kwargs):
            pass

        def warning(self, *args, **kwargs):
            pass

        def error(self, *args, **kwargs):
            pass

    class _FakeWorkerConfig:
        pass

    stubs = {
        "ray": fake_ray,
        "ray.util": fake_ray_util,
        "ray.util.placement_group": fake_pg_mod,
        "ray.util.scheduling_strategies": fake_sched_mod,
        "ray.runtime_env": fake_runtime_env_mod,
        "ray._private": fake_ray_private,
        "ray._private.async_compat": fake_async_compat,
        "ray._private.worker": fake_ray_worker,
        "transformers": _make_stub_module("transformers", set_seed=lambda seed=0: None),
        "roll": _make_stub_module("roll"),
        "roll.platforms": _make_stub_module("roll.platforms", current_platform=_FakePlatform()),
        "roll.utils": _make_stub_module("roll.utils"),
        "roll.utils.constants": _make_stub_module("roll.utils.constants", RAY_NAMESPACE="roll"),
        "roll.utils.import_utils": _make_stub_module(
            "roll.utils.import_utils", safe_import_class=lambda *a, **kw: None
        ),
        "roll.utils.logging": _make_stub_module(
            "roll.utils.logging", get_logger=lambda: _FakeLogger()
        ),
        "roll.utils.config_utils": _make_stub_module(
            "roll.utils.config_utils",
            calculate_megatron_dp_size=lambda *a, **kw: 1,
            validate_megatron_batch_size=lambda *a, **kw: None,
        ),
        "roll.utils.ray_utils": _make_stub_module(
            "roll.utils.ray_utils",
            get_visible_gpus=_FakeRemoteFn("get_visible_gpus"),
            get_node_rank=_FakeRemoteFn("get_node_rank"),
        ),
        "roll.configs": _make_stub_module("roll.configs"),
        "roll.configs.worker_config": _make_stub_module(
            "roll.configs.worker_config",
            WorkerConfig=_FakeWorkerConfig,
            is_actor_infer_overlapping_with_any_cluster=lambda *a, **kw: False,
        ),
        "roll.distributed": _make_stub_module("roll.distributed"),
        "roll.distributed.executor": _make_stub_module("roll.distributed.executor"),
        "roll.distributed.executor.worker": _make_stub_module(
            "roll.distributed.executor.worker", Worker=object, RankInfo=object
        ),
        "roll.distributed.executor.model_update_group": _make_stub_module(
            "roll.distributed.executor.model_update_group", ModelUpdateGroup=object
        ),
        "roll.distributed.scheduler": _make_stub_module("roll.distributed.scheduler"),
        "roll.distributed.scheduler.decorator": _make_stub_module(
            "roll.distributed.scheduler.decorator",
            BIND_WORKER_METHOD_FLAG="_bind",
            Dispatch=object,
            get_predefined_dispatch_fn=lambda *a, **kw: None,
            func_generator=lambda *a, **kw: None,
            get_predefined_execute_fn=lambda *a, **kw: None,
            collect_all_to_all=None,
            dispatch_one_to_all=None,
        ),
        "roll.distributed.scheduler.protocol": _make_stub_module(
            "roll.distributed.scheduler.protocol", DataProto=object
        ),
        "roll.distributed.scheduler.transfer_backend": _make_stub_module(
            "roll.distributed.scheduler.transfer_backend",
            init_transfer_backend=lambda *a, **kw: None,
        ),
        "roll.utils.checkpoint_manager": _make_stub_module(
            "roll.utils.checkpoint_manager",
            CheckpointManager=lambda **kw: SimpleNamespace(**kw),
            download_model=lambda *a, **kw: "",
            get_latest_ckpt=lambda *a, **kw: None,
        ),
        "roll.utils.functionals": _make_stub_module(
            "roll.utils.functionals", reduce_metrics=lambda m: dict(m)
        ),
        "roll.utils.telemetry": _make_stub_module(
            "roll.utils.telemetry",
            init_telemetry=lambda *a, **kw: None,
            shutdown_telemetry=lambda *a, **kw: None,
            start_otel_collector=lambda *a, **kw: None,
        ),
        "roll.utils.tracking": _make_stub_module(
            "roll.utils.tracking",
            create_tracker=lambda *a, **kw: None,
            inject_gpu_type_info=lambda *a, **kw: None,
        ),
        "roll.utils.worker_state": _make_stub_module(
            "roll.utils.worker_state", WorkerState=lambda: SimpleNamespace(log_history=[])
        ),
    }
    for name, mod in stubs.items():
        monkeypatch.setitem(sys.modules, name, mod)

    def _exec_module(mod_name: str, rel_path: str):
        spec = importlib.util.spec_from_file_location(mod_name, ROLL_ROOT / rel_path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, mod_name, module)
        spec.loader.exec_module(module)
        return module

    rm_mod = _exec_module(
        "roll.distributed.scheduler.resource_manager",
        "roll/distributed/scheduler/resource_manager.py",
    )
    cluster_mod = _exec_module(
        "roll.distributed.executor.cluster",
        "roll/distributed/executor/cluster.py",
    )
    base_config_mod = _exec_module(
        "roll.configs.base_config",
        "roll/configs/base_config.py",
    )
    base_pipeline_mod = _exec_module(
        "roll.pipeline.base_pipeline",
        "roll/pipeline/base_pipeline.py",
    )
    return SimpleNamespace(
        ray=fake_ray,
        rm_mod=rm_mod,
        cluster_mod=cluster_mod,
        base_config_mod=base_config_mod,
        base_pipeline_mod=base_pipeline_mod,
        runtime_env_cls=_FakeRuntimeEnv,
    )


def _setup_ray_mocks(monkeypatch, env, *, nodes, available_gpu, node_ranks):
    created_bundles = []
    pg_by_index = {}

    def _fake_placement_group(bundles):
        pg = _FakePG(bundles, len(created_bundles))
        created_bundles.append(bundles)
        pg_by_index[pg] = pg.index
        return pg

    def _fake_ray_get(refs):
        results = []
        for ref in refs:
            if ref.fn == "pg_ready":
                results.append(None)
            elif ref.fn == "get_visible_gpus":
                results.append(["0", "1", "2", "3", "4", "5", "6", "7"])
            elif ref.fn == "get_node_rank":
                idx = pg_by_index[ref.options["placement_group"]]
                results.append(node_ranks[idx])
            else:
                raise AssertionError(f"Unexpected remote ref: {ref}")
        return results

    monkeypatch.setattr(env.ray, "nodes", lambda: nodes)
    monkeypatch.setattr(env.ray, "available_resources", lambda: {"GPU": available_gpu})
    monkeypatch.setattr(env.ray.util, "placement_group", _fake_placement_group)
    monkeypatch.setattr(env.ray, "get", _fake_ray_get)
    monkeypatch.setattr(
        env.ray,
        "get_runtime_context",
        lambda: SimpleNamespace(gcs_address="127.0.0.1:6379"),
    )
    monkeypatch.setattr(env.rm_mod, "get_visible_gpus", _FakeRemoteFn("get_visible_gpus"))
    monkeypatch.setattr(env.rm_mod, "get_node_rank", _FakeRemoteFn("get_node_rank"))
    return created_bundles


def test_strict_node_placement_pins_head_to_rank0_and_constrains_bundles(monkeypatch):
    env = _load_target_modules(monkeypatch)
    nodes = [
        {
            "NodeID": "node-dead",
            "Alive": False,
            "Resources": {"GPU": 8, "CPU": 256, "node:10.0.0.99": 1.0},
        },
        {
            "NodeID": "node-b",
            "Alive": True,
            "Resources": {"GPU": 8, "CPU": 96, "node:10.0.0.12": 1.0},
        },
        {
            "NodeID": "node-a",
            "Alive": True,
            "Resources": {"GPU": 8, "CPU": 128, "node:10.0.0.11": 1.0},
        },
        {
            "NodeID": "node-head",
            "Alive": True,
            "Resources": {
                "GPU": 8,
                "CPU": 64,
                "node:__internal_head__": 1.0,
                "node:10.0.0.10": 1.0,
            },
        },
    ]
    created_bundles = _setup_ray_mocks(
        monkeypatch, env, nodes=nodes, available_gpu=24, node_ranks=[0, 1, 2]
    )

    rm = env.rm_mod.ResourceManager(8, 3, strict_node_placement=True)

    assert rm.node_rank_to_node_id[0] == "node-head"
    assert rm.node_rank_to_node_id == {0: "node-head", 1: "node-a", 2: "node-b"}
    assert set(rm.node_rank_to_node_id) == {0, 1, 2}
    assert len(created_bundles) == 3

    expected_pin_keys = ["node:__internal_head__", "node:10.0.0.11", "node:10.0.0.12"]
    for bundles, pin_key in zip(created_bundles, expected_pin_keys):
        assert len(bundles) == 1
        bundle = bundles[0]
        assert any(k.startswith("node:") for k in bundle)
        assert bundle[pin_key] == 0.001
        assert "node:10.0.0.99" not in bundle

    allocated = rm.allocate_placement_group(world_size=3, device_mapping=[0, 8, 16])
    assert [group[0]["node_id"] for group in allocated] == [
        "node-head",
        "node-a",
        "node-b",
    ]


def test_strict_node_placement_respects_expected_node_ids_and_missing_node(monkeypatch):
    env = _load_target_modules(monkeypatch)
    nodes = [
        {
            "NodeID": "node-a",
            "Alive": True,
            "Resources": {"GPU": 8, "CPU": 128, "node:10.0.0.11": 1.0},
        },
        {
            "NodeID": "node-b",
            "Alive": True,
            "Resources": {"GPU": 8, "CPU": 96, "node:10.0.0.12": 1.0},
        },
        {
            "NodeID": "node-head",
            "Alive": True,
            "Resources": {"GPU": 8, "CPU": 64, "node:__internal_head__": 1.0},
        },
    ]
    _setup_ray_mocks(monkeypatch, env, nodes=nodes, available_gpu=24, node_ranks=[0, 1, 2])

    rm = env.rm_mod.ResourceManager(
        8, 3, strict_node_placement=True, expected_node_ids=["node-head", "node-b", "node-a"]
    )
    assert rm.node_rank_to_node_id == {0: "node-head", 1: "node-b", 2: "node-a"}

    with pytest.raises(RuntimeError, match="node-missing"):
        env.rm_mod.ResourceManager(
            8, 3, strict_node_placement=True, expected_node_ids=["node-head", "node-missing"]
        )


def test_strict_node_placement_requires_head_node(monkeypatch):
    env = _load_target_modules(monkeypatch)
    nodes = [
        {
            "NodeID": "node-a",
            "Alive": True,
            "Resources": {"GPU": 8, "CPU": 128, "node:10.0.0.11": 1.0},
        },
    ]
    _setup_ray_mocks(monkeypatch, env, nodes=nodes, available_gpu=8, node_ranks=[0])

    with pytest.raises(RuntimeError, match="node:__internal_head__"):
        env.rm_mod.ResourceManager(8, 1, strict_node_placement=True)


def test_strict_node_placement_rejects_duplicate_node_ranks(monkeypatch):
    env = _load_target_modules(monkeypatch)
    nodes = [
        {
            "NodeID": "node-head",
            "Alive": True,
            "Resources": {"GPU": 8, "CPU": 64, "node:__internal_head__": 1.0},
        },
        {
            "NodeID": "node-a",
            "Alive": True,
            "Resources": {"GPU": 8, "CPU": 128, "node:10.0.0.11": 1.0},
        },
    ]
    _setup_ray_mocks(monkeypatch, env, nodes=nodes, available_gpu=16, node_ranks=[0, 0])

    with pytest.raises(RuntimeError, match="node_ranks"):
        env.rm_mod.ResourceManager(8, 2, strict_node_placement=True)


def test_strict_node_placement_rejects_head_not_rank_zero(monkeypatch):
    env = _load_target_modules(monkeypatch)
    nodes = [
        {
            "NodeID": "node-head",
            "Alive": True,
            "Resources": {"GPU": 8, "CPU": 64, "node:__internal_head__": 1.0},
        },
        {
            "NodeID": "node-a",
            "Alive": True,
            "Resources": {"GPU": 8, "CPU": 128, "node:10.0.0.11": 1.0},
        },
    ]
    _setup_ray_mocks(monkeypatch, env, nodes=nodes, available_gpu=16, node_ranks=[1, 0])

    with pytest.raises(RuntimeError, match="node_rank=0"):
        env.rm_mod.ResourceManager(8, 2, strict_node_placement=True)


def test_default_non_strict_preserves_legacy_k1_and_4key_dicts(monkeypatch):
    env = _load_target_modules(monkeypatch)
    nodes = [
        {
            "NodeID": "node-head",
            "Alive": True,
            "Resources": {"GPU": 8, "CPU": 64, "node:__internal_head__": 1.0},
        },
    ]
    _setup_ray_mocks(monkeypatch, env, nodes=nodes, available_gpu=8, node_ranks=[0])

    rm_k1 = env.rm_mod.ResourceManager(8, 1)
    assert rm_k1.strict_node_placement is False
    allocated_k1 = rm_k1.allocate_placement_group(world_size=1, device_mapping=[0])
    assert allocated_k1 == [
        [
            {
                "node_rank": 0,
                "gpu_rank": 0,
                "placement_group": rm_k1.nodes_placement_group(0),
                "ray_address": "127.0.0.1:6379",
            }
        ]
    ]
    assert set(allocated_k1[0][0]) == {"node_rank", "gpu_rank", "placement_group", "ray_address"}

    legacy_rm = env.rm_mod.ResourceManager.__new__(env.rm_mod.ResourceManager)
    legacy_rm.num_nodes = 2
    legacy_rm.gpu_per_node = 4
    legacy_rm.node2pg = {0: "pg-0", 1: "pg-1"}

    allocated_gpu = legacy_rm.allocate_placement_group(world_size=2, device_mapping=[0, 4])
    assert allocated_gpu == [
        [{"node_rank": 0, "gpu_rank": 0, "placement_group": "pg-0", "ray_address": "127.0.0.1:6379"}],
        [{"node_rank": 1, "gpu_rank": 0, "placement_group": "pg-1", "ray_address": "127.0.0.1:6379"}],
    ]
    allocated_cpu = legacy_rm.allocate_placement_group(world_size=2)
    assert allocated_cpu == [
        [{"node_rank": 0, "gpu_rank": None, "placement_group": "pg-0", "ray_address": "127.0.0.1:6379"}],
        [{"node_rank": 1, "gpu_rank": None, "placement_group": "pg-1", "ray_address": "127.0.0.1:6379"}],
    ]


def test_cluster_injects_node_rank_without_clobbering_worker_secret_path_and_exports_dp_map(
    monkeypatch,
):
    env = _load_target_modules(monkeypatch)
    monkeypatch.setenv("RISE_INTERACT_BRIDGE_SECRET_FILE", "/master/path/.rise_bridge_secret.json")

    captured_options = []

    class _FakeActor:
        def __init__(self, idx):
            self.idx = idx
            self.get_master_addr_and_port = SimpleNamespace(
                remote=lambda: ("10.0.0.10", 29500)
            )

    class _FakeWorkerCls:
        __ray_metadata__ = SimpleNamespace(modified_class=object)

        @staticmethod
        def options(**worker_options):
            captured_options.append(worker_options)

            def _remote(worker_config=None):
                return _FakeActor(len(captured_options) - 1)

            return SimpleNamespace(remote=_remote)

    monkeypatch.setattr(env.ray, "get", lambda ref: ref)

    rm = SimpleNamespace(
        strict_node_placement=True,
        num_nodes=2,
        allocate_placement_group=lambda device_mapping, world_size: [
            [
                {
                    "node_rank": 0,
                    "gpu_rank": 0,
                    "placement_group": "pg-0",
                    "ray_address": "127.0.0.1:6379",
                    "node_id": "node-head",
                }
            ],
            [
                {
                    "node_rank": 1,
                    "gpu_rank": 0,
                    "placement_group": "pg-1",
                    "ray_address": "127.0.0.1:6379",
                    "node_id": "node-a",
                }
            ],
        ],
    )

    cluster = env.cluster_mod.Cluster.__new__(env.cluster_mod.Cluster)
    cluster.cluster_name = "actor_train"
    cluster.worker_cls = _FakeWorkerCls
    cluster.resource_manager = rm
    cluster.placement_groups = None
    cluster.worker_config = SimpleNamespace(
        device_mapping=[0, 8],
        world_size=2,
        system_envs={},
        max_concurrency=1,
        resource_placement_groups=None,
    )
    cluster.workers = []
    cluster.rank2placement_groups = {}
    cluster.master_addr = None
    cluster.master_port = None
    cluster.world_size = 2

    cluster._create_workers()

    assert len(captured_options) == 2
    for expected_rank, opts in enumerate(captured_options):
        env_vars = opts["runtime_env"]["env_vars"] if isinstance(opts["runtime_env"], dict) else opts["runtime_env"].env_vars
        assert env_vars["NODE_RANK"] == str(expected_rank)
        assert "RISE_INTERACT_BRIDGE_SECRET_FILE" not in env_vars

    assert cluster.dp_rank_to_node_rank() == {0: 0, 1: 1}
    assert cluster.dp_rank_to_node_rank() == {
        rank: int(pgs[0]["node_rank"])
        for rank, pgs in cluster.rank2placement_groups.items()
    }


def test_cluster_node_rank_and_node_local_rank_strict_opt_in_only(monkeypatch):
    env = _load_target_modules(monkeypatch)
    monkeypatch.setattr(env.ray, "get", lambda ref: ref)

    def _run_cluster(*, strict_node_placement: bool):
        captured_options = []

        class _FakeActor:
            def __init__(self, idx):
                self.idx = idx
                self.get_master_addr_and_port = SimpleNamespace(
                    remote=lambda: ("10.0.0.10", 29500)
                )

        class _FakeWorkerCls:
            __ray_metadata__ = SimpleNamespace(modified_class=object)

            @staticmethod
            def options(**worker_options):
                captured_options.append(worker_options)

                def _remote(worker_config=None):
                    return _FakeActor(len(captured_options) - 1)

                return SimpleNamespace(remote=_remote)

        rm = SimpleNamespace(
            strict_node_placement=strict_node_placement,
            num_nodes=2,
            allocate_placement_group=lambda device_mapping, world_size: [
                [{"node_rank": 0, "gpu_rank": 0, "placement_group": "pg-0", "ray_address": "127.0.0.1:6379", "node_id": "n0"}],
                [{"node_rank": 1, "gpu_rank": 0, "placement_group": "pg-1", "ray_address": "127.0.0.1:6379", "node_id": "n1"}],
                [{"node_rank": 0, "gpu_rank": 1, "placement_group": "pg-0", "ray_address": "127.0.0.1:6379", "node_id": "n0"}],
                [{"node_rank": 1, "gpu_rank": 1, "placement_group": "pg-1", "ray_address": "127.0.0.1:6379", "node_id": "n1"}],
            ],
        )

        cluster = env.cluster_mod.Cluster.__new__(env.cluster_mod.Cluster)
        cluster.cluster_name = "actor_train"
        cluster.worker_cls = _FakeWorkerCls
        cluster.resource_manager = rm
        cluster.placement_groups = None
        cluster.worker_config = SimpleNamespace(
            device_mapping=[0, 8, 1, 9],
            world_size=4,
            system_envs={},
            max_concurrency=1,
            resource_placement_groups=None,
        )
        cluster.workers = []
        cluster.rank2placement_groups = {}
        cluster.master_addr = None
        cluster.master_port = None
        cluster.world_size = 4
        cluster._create_workers()
        return [
            opts["runtime_env"]["env_vars"]
            if isinstance(opts["runtime_env"], dict)
            else opts["runtime_env"].env_vars
            for opts in captured_options
        ]

    strict_envs = _run_cluster(strict_node_placement=True)
    assert [e["LOCAL_RANK"] for e in strict_envs] == ["0", "0", "0", "0"]
    assert [e["NODE_RANK"] for e in strict_envs] == ["0", "1", "0", "1"]
    assert [e["ROLL_NODE_LOCAL_RANK"] for e in strict_envs] == ["0", "0", "1", "1"]

    legacy_envs = _run_cluster(strict_node_placement=False)
    assert [e["LOCAL_RANK"] for e in legacy_envs] == ["0", "0", "0", "0"]
    for e in legacy_envs:
        assert "NODE_RANK" not in e
        assert "ROLL_NODE_LOCAL_RANK" not in e


def test_resource_manager_sanitizes_node_ip_keys_in_errors(monkeypatch):
    env = _load_target_modules(monkeypatch)
    assert env.rm_mod._sanitize_resource_key("node:10.20.30.40") == "node:<redacted>"
    assert env.rm_mod._sanitize_resource_key("node:__internal_head__") == "node:__internal_head__"

    with pytest.raises(RuntimeError) as exc_info:
        env.rm_mod._node_pin_resource_key(
            {
                "NodeID": "node-no-pin",
                "Resources": {"GPU": 8, "CPU": 64, "custom_node:10.20.30.40": 1.0},
            }
        )
    message = str(exc_info.value)
    assert "10.20.30.40" not in message
    assert "node:<redacted>" in message


def test_base_config_default_and_base_pipeline_passthrough(monkeypatch):
    env = _load_target_modules(monkeypatch)
    fields = {f.name: f for f in dataclasses.fields(env.base_config_mod.BaseConfig)}
    assert "strict_node_placement" in fields
    assert fields["strict_node_placement"].default is False

    seen_kwargs = []

    class _RecordingRM:
        def __init__(self, **kwargs):
            seen_kwargs.append(kwargs)

    monkeypatch.delenv("ROLL_TAG_GPU_TYPE", raising=False)
    monkeypatch.delenv("ROLL_OTEL_ENABLED", raising=False)
    monkeypatch.setattr(env.base_pipeline_mod, "ResourceManager", _RecordingRM)
    monkeypatch.setattr(env.base_pipeline_mod, "set_seed", lambda seed=0: None)
    monkeypatch.setattr(
        env.base_pipeline_mod, "CheckpointManager", lambda **kw: SimpleNamespace(**kw)
    )
    monkeypatch.setattr(env.base_pipeline_mod, "create_tracker", lambda *a, **kw: None)
    monkeypatch.setattr(env.base_pipeline_mod, "init_transfer_backend", lambda *a, **kw: None)
    cfg = SimpleNamespace(
        seed=42,
        num_nodes=2,
        num_gpus_per_node=8,
        strict_node_placement=True,
        checkpoint_config={},
        to_dict=lambda: {},
        tracker_kwargs={},
        track_with="stdout",
        exp_name="test",
        transfer_backend=None,
        resume_from_checkpoint=False,
        auto_resume=False,
    )
    env.base_pipeline_mod.BasePipeline(cfg)
    assert seen_kwargs == [
        {"num_nodes": 2, "num_gpus_per_node": 8, "strict_node_placement": True}
    ]
