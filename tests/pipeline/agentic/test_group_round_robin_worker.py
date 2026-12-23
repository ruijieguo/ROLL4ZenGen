import asyncio
import importlib
import importlib.util
import os
import stat
import sys
import threading
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

ROLL_ROOT = Path(__file__).resolve().parents[3]


def _make_stub_module(name: str, **attrs) -> types.ModuleType:
    mod = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(mod, key, value)
    return mod


def _has_real_deps() -> bool:
    try:
        import omegaconf  # noqa: F401
        import ray  # noqa: F401
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError:
        return False
    return True


class _FakeDictConfig(dict):
    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc

    def __setattr__(self, key, value):
        self[key] = value


class _FakeLogger:
    def info(self, *args, **kwargs):
        pass

    def debug(self, *args, **kwargs):
        pass

    def warning(self, *args, **kwargs):
        pass

    def error(self, *args, **kwargs):
        pass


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
            agentic_config_mod=importlib.import_module("roll.pipeline.agentic.agentic_config"),
            proxy_server_mod=importlib.import_module("roll.pipeline.agentic.proxy.proxy_server"),
            env_worker_mod=importlib.import_module("roll.pipeline.agentic.environment_worker"),
            cluster_mod=importlib.import_module("roll.distributed.executor.cluster"),
            worker_mod=importlib.import_module("roll.distributed.executor.worker"),
            dict_config_cls=importlib.import_module("omegaconf").DictConfig,
            pg_strategy_cls=importlib.import_module(
                "ray.util.scheduling_strategies"
            ).PlacementGroupSchedulingStrategy,
            node_affinity_cls=importlib.import_module(
                "ray.util.scheduling_strategies"
            ).NodeAffinitySchedulingStrategy,
            has_real_deps=True,
        )

    class _FakePGStrategy:
        def __init__(self, placement_group):
            self.placement_group = placement_group

    class _FakeNodeAffinityStrategy:
        def __init__(self, node_id, soft=False):
            self.node_id = node_id
            self.soft = soft

    class _FakeWorkerConfig:
        pass

    class _FakeProcessorMixin:
        pass

    class _FakeWorker:
        def __init__(self, worker_config):
            self.worker_config = worker_config
            self.rank = 0

        @property
        def logger(self):
            return _FakeLogger()

        def initialize(self, pipeline_config, *args, **kwargs):
            self.pipeline_config = pipeline_config

        @staticmethod
        def get_free_port():
            return 12345

    class _FakeDataProto:
        def __init__(self, meta_info=None):
            self.meta_info = dict(meta_info or {})

    class _FakeDispatch:
        ONE_TO_ALL = "ONE_TO_ALL"

    class _NullCtx:
        def __enter__(self):
            return None

        def __exit__(self, exc_type, exc, tb):
            return False

    fake_ray_util = _make_stub_module("ray.util")
    fake_sched_mod = _make_stub_module(
        "ray.util.scheduling_strategies",
        PlacementGroupSchedulingStrategy=_FakePGStrategy,
        NodeAffinitySchedulingStrategy=_FakeNodeAffinityStrategy,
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
        get=lambda items: items,
        remote=lambda fn: fn,
    )

    fake_worker_mod = _make_stub_module(
        "roll.distributed.executor.worker", Worker=_FakeWorker, RankInfo=object
    )

    stubs = {
        "omegaconf": _make_stub_module("omegaconf", DictConfig=_FakeDictConfig),
        "ray": fake_ray,
        "ray.util": fake_ray_util,
        "ray.util.placement_group": _make_stub_module(
            "ray.util.placement_group", PlacementGroup=object
        ),
        "ray.util.scheduling_strategies": fake_sched_mod,
        "ray.runtime_env": fake_runtime_env_mod,
        "ray._private": fake_ray_private,
        "ray._private.async_compat": fake_async_compat,
        "ray._private.worker": fake_ray_worker,
        "transformers": _make_stub_module(
            "transformers",
            PreTrainedTokenizer=object,
            ProcessorMixin=_FakeProcessorMixin,
        ),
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
        "roll.utils.context_managers": _make_stub_module(
            "roll.utils.context_managers", local_profiler=lambda: _NullCtx()
        ),
        "roll.utils.checkpoint_manager": _make_stub_module(
            "roll.utils.checkpoint_manager", download_model=lambda path: path
        ),
        "roll.configs": _make_stub_module("roll.configs"),
        "roll.configs.worker_config": _make_stub_module(
            "roll.configs.worker_config",
            WorkerConfig=_FakeWorkerConfig,
            is_actor_infer_overlapping_with_any_cluster=lambda *a, **kw: False,
        ),
        "roll.models": _make_stub_module("roll.models"),
        "roll.models.model_providers": _make_stub_module(
            "roll.models.model_providers",
            default_tokenizer_provider=lambda *a, **kw: object(),
            default_processor_provider=lambda *a, **kw: None,
            get_extra_data_provider=lambda *a, **kw: None,
        ),
        "roll.distributed": _make_stub_module("roll.distributed"),
        "roll.distributed.executor": _make_stub_module("roll.distributed.executor"),
        "roll.distributed.executor.worker": fake_worker_mod,
        "roll.distributed.scheduler": _make_stub_module("roll.distributed.scheduler"),
        "roll.distributed.scheduler.decorator": _make_stub_module(
            "roll.distributed.scheduler.decorator",
            BIND_WORKER_METHOD_FLAG="_bind",
            Dispatch=_FakeDispatch,
            register=lambda **kw: (lambda fn: fn),
            get_predefined_dispatch_fn=lambda *a, **kw: None,
            func_generator=lambda *a, **kw: None,
            get_predefined_execute_fn=lambda *a, **kw: None,
            collect_all_to_all=None,
            dispatch_one_to_all=None,
        ),
        "roll.distributed.scheduler.protocol": _make_stub_module(
            "roll.distributed.scheduler.protocol", DataProto=_FakeDataProto
        ),
        "roll.distributed.scheduler.resource_manager": _make_stub_module(
            "roll.distributed.scheduler.resource_manager", ResourceManager=object
        ),
        "roll.pipeline": _make_stub_module("roll.pipeline"),
        "roll.pipeline.agentic": _make_stub_module("roll.pipeline.agentic"),
        "roll.pipeline.agentic.proxy": _make_stub_module("roll.pipeline.agentic.proxy"),
        "roll.pipeline.agentic.proxy.router": _make_stub_module(
            "roll.pipeline.agentic.proxy.router", create_proxy_router=lambda: None
        ),
        "roll.pipeline.agentic.env_manager": _make_stub_module("roll.pipeline.agentic.env_manager"),
        "roll.pipeline.agentic.env_manager.base_env_manager": _make_stub_module(
            "roll.pipeline.agentic.env_manager.base_env_manager", BaseEnvManager=object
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

    _exec_module("roll.configs.base_config", "roll/configs/base_config.py")
    agentic_config_mod = _exec_module(
        "roll.pipeline.agentic.agentic_config",
        "roll/pipeline/agentic/agentic_config.py",
    )
    proxy_server_mod = _exec_module(
        "roll.pipeline.agentic.proxy.proxy_server",
        "roll/pipeline/agentic/proxy/proxy_server.py",
    )
    env_worker_mod = _exec_module(
        "roll.pipeline.agentic.environment_worker",
        "roll/pipeline/agentic/environment_worker.py",
    )
    cluster_mod = _exec_module(
        "roll.distributed.executor.cluster",
        "roll/distributed/executor/cluster.py",
    )
    return SimpleNamespace(
        ray=fake_ray,
        agentic_config_mod=agentic_config_mod,
        proxy_server_mod=proxy_server_mod,
        env_worker_mod=env_worker_mod,
        cluster_mod=cluster_mod,
        worker_mod=fake_worker_mod,
        dict_config_cls=_FakeDictConfig,
        pg_strategy_cls=_FakePGStrategy,
        node_affinity_cls=_FakeNodeAffinityStrategy,
        has_real_deps=False,
    )


def _build_agentic_config(env, num_env_groups: int):
    cfg = env.agentic_config_mod.AgenticConfig.__new__(env.agentic_config_mod.AgenticConfig)
    cfg.custom_envs = env.dict_config_cls(
        {
            "RiseInteract": env.dict_config_cls(
                {
                    "env_type": "rise_interact",
                    "env_config": {},
                }
            )
        }
    )
    return cfg


def _make_worker(env, *, env_configs: dict, proxy_host: str = "0.0.0.0", rank: int = 0):
    worker = env.env_worker_mod.EnvironmentWorker.__new__(env.env_worker_mod.EnvironmentWorker)
    worker.worker_config = SimpleNamespace(
        model_args=SimpleNamespace(model_name_or_path="dummy-model"),
        proxy_host=proxy_host,
        env_configs={rank: env_configs},
    )
    worker.rank = rank
    worker.env_managers = {}
    worker.tokenizer = None
    worker.processor = None
    worker.env_configs = env_configs
    worker.thread_lock = threading.Lock()
    worker._lifecycle_lock = threading.Lock()
    worker.output_queue = None
    worker.mode = "train"
    worker.proxy_server = None
    worker._proxy_executor = None
    worker._rollout_loop_started = False
    worker._rollout_loop_finished = False
    worker._logger = _FakeLogger()
    worker.get_free_port = lambda: 45678
    return worker


def _patch_worker_init_deps(monkeypatch, env, env_manager_cls):
    monkeypatch.setattr(env.worker_mod.Worker, "initialize", lambda self, pipeline_config: None)
    monkeypatch.setattr(env.env_worker_mod, "download_model", lambda path: path)
    monkeypatch.setattr(env.env_worker_mod, "default_tokenizer_provider", lambda *a, **kw: object())
    monkeypatch.setattr(env.env_worker_mod, "default_processor_provider", lambda *a, **kw: None)
    monkeypatch.setattr(env.env_worker_mod, "get_extra_data_provider", lambda *a, **kw: None)
    monkeypatch.setattr(env.env_worker_mod, "safe_import_class", lambda path: env_manager_cls)


def test_group_round_robin_keeps_every_group_atomic_across_k_workers(monkeypatch):
    env = _load_target_modules(monkeypatch)
    em_cfg = env.agentic_config_mod.EnvManagerConfig(
        num_env_groups=10,
        group_size=4,
        tags=["RiseInteract"],
        num_groups_partition=[10],
        num_worker_nodes=5,
        group_placement_mode="group_round_robin",
    )
    assert em_cfg.world_size == 5
    assert em_cfg.max_env_num_per_worker == 8
    assert em_cfg.proxy_host == "0.0.0.0"
    assert em_cfg.pin_workers_to_nodes is False

    cfg = _build_agentic_config(env, num_env_groups=10)
    cfg.make_env_configs(em_cfg)

    assert set(em_cfg.env_configs.keys()) == {0, 1, 2, 3, 4}
    group_to_workers = {}
    for worker_rank in range(5):
        rank_envs = em_cfg.env_configs[worker_rank]
        assert len(rank_envs) == 8
        for env_id, entry in rank_envs.items():
            gid = entry["group_id"]
            assert worker_rank == gid % 5
            assert entry["node_rank"] == worker_rank
            group_to_workers.setdefault(gid, set()).add(worker_rank)
    assert set(group_to_workers.keys()) == set(range(10))
    assert all(len(ranks) == 1 for ranks in group_to_workers.values())


def test_group_round_robin_uneven_and_fewer_groups_than_k(monkeypatch):
    env = _load_target_modules(monkeypatch)
    cfg = _build_agentic_config(env, num_env_groups=7)

    em_uneven = env.agentic_config_mod.EnvManagerConfig(
        num_env_groups=7,
        group_size=4,
        tags=["RiseInteract"],
        num_groups_partition=[7],
        num_worker_nodes=5,
        group_placement_mode="group_round_robin",
    )
    assert em_uneven.world_size == 5
    cfg.make_env_configs(em_uneven)

    assert set(em_uneven.env_configs.keys()) == {0, 1, 2, 3, 4}
    assert [len(em_uneven.env_configs[r]) for r in range(5)] == [8, 8, 4, 4, 4]
    group_to_workers = {}
    for worker_rank, rank_envs in em_uneven.env_configs.items():
        for entry in rank_envs.values():
            gid = entry["group_id"]
            assert worker_rank == gid % 5
            assert entry["node_rank"] == worker_rank
            group_to_workers.setdefault(gid, set()).add(worker_rank)
    assert all(len(ranks) == 1 for ranks in group_to_workers.values())

    em_fewer = env.agentic_config_mod.EnvManagerConfig(
        num_env_groups=2,
        group_size=4,
        tags=["RiseInteract"],
        num_groups_partition=[2],
        num_worker_nodes=5,
        group_placement_mode="group_round_robin",
    )
    assert em_fewer.world_size == 2
    cfg.make_env_configs(em_fewer)

    assert set(em_fewer.env_configs.keys()) == {0, 1}
    assert [len(em_fewer.env_configs[r]) for r in range(2)] == [4, 4]
    for worker_rank, rank_envs in em_fewer.env_configs.items():
        assert len(rank_envs) > 0
        for entry in rank_envs.values():
            assert worker_rank == entry["group_id"] % 2
            assert entry["node_rank"] == worker_rank

    em_clamped = env.agentic_config_mod.EnvManagerConfig(
        num_env_groups=7,
        group_size=4,
        max_env_num_per_worker=4,
        tags=["RiseInteract"],
        num_groups_partition=[7],
        num_worker_nodes=5,
        group_placement_mode="group_round_robin",
    )
    assert em_clamped.max_env_num_per_worker == 8

    with pytest.raises(ValueError, match="num_worker_nodes"):
        env.agentic_config_mod.EnvManagerConfig(
            num_env_groups=4,
            group_size=2,
            num_worker_nodes=0,
            group_placement_mode="group_round_robin",
        )
    with pytest.raises(ValueError, match="group_placement_mode"):
        env.agentic_config_mod.EnvManagerConfig(
            num_env_groups=4,
            group_size=2,
            group_placement_mode="invalid",
        )


def test_contiguous_default_unchanged(monkeypatch):
    env = _load_target_modules(monkeypatch)
    em_cfg = env.agentic_config_mod.EnvManagerConfig(
        num_env_groups=5,
        group_size=4,
        max_env_num_per_worker=6,
        tags=["RiseInteract"],
        num_groups_partition=[5],
    )
    assert em_cfg.group_placement_mode == "contiguous"
    assert em_cfg.num_worker_nodes is None
    assert em_cfg.proxy_host == "0.0.0.0"
    assert em_cfg.pin_workers_to_nodes is False
    assert em_cfg.world_size == 4

    cfg = _build_agentic_config(env, num_env_groups=5)
    cfg.make_env_configs(em_cfg)

    seen_env_ids = set()
    for worker_rank, rank_envs in em_cfg.env_configs.items():
        for env_id, entry in rank_envs.items():
            assert worker_rank == env_id // 6
            assert "node_rank" not in entry
            seen_env_ids.add(env_id)
    assert seen_env_ids == set(range(20))


def test_proxy_server_loopback_url_and_0600_secret_validation(monkeypatch, tmp_path):
    env = _load_target_modules(monkeypatch)
    proxy_cls = env.proxy_server_mod.ProxyServer

    monkeypatch.setattr(
        proxy_cls,
        "_get_public_ip",
        lambda self: (_ for _ in ()).throw(AssertionError("_get_public_ip must not be called")),
    )
    for loopback_host in ("127.0.0.1", "localhost", "::1"):
        srv = proxy_cls(host=loopback_host, port=0)
        assert srv.url == f"http://{loopback_host}:{srv.port}"

    monkeypatch.setattr(proxy_cls, "_get_public_ip", lambda self: "203.0.113.7")
    default_srv = proxy_cls(port=0)
    assert default_srv.url == f"http://203.0.113.7:{default_srv.port}"

    class _DummyEnvManager:
        def __init__(self, **kwargs):
            pass

        def stop(self):
            pass

    _patch_worker_init_deps(monkeypatch, env, _DummyEnvManager)
    proxy_calls = []

    class _SpyProxyServer:
        def __init__(self, host="0.0.0.0", port=0):
            proxy_calls.append((host, port))
            self.host = host
            self.port = port
            self.url = f"http://{host}:{port}"

        def start(self, timeout=30):
            pass

        def register_handler(self, env_id, handler):
            pass

        def stop(self, timeout=5):
            pass

    monkeypatch.setattr(env.env_worker_mod, "ProxyServer", _SpyProxyServer)

    env_configs = {
        0: {
            "env_manager_cls": "fake.proxy_env_manager.FakeEnvManager",
            "env_type": "rise_interact",
        }
    }

    bad_mode_file = tmp_path / "secret_0644.json"
    bad_mode_file.write_text('{"bridge_url":"http://127.0.0.1:9000","token":"tok"}')
    os.chmod(bad_mode_file, 0o644)
    assert stat.S_IMODE(os.lstat(bad_mode_file).st_mode) == 0o644
    monkeypatch.setenv("RISE_INTERACT_BRIDGE_SECRET_FILE", str(bad_mode_file))
    worker = _make_worker(env, env_configs=dict(env_configs), proxy_host="127.0.0.1")
    with pytest.raises(RuntimeError):
        asyncio.run(worker.initialize(SimpleNamespace(), None, None))
    assert proxy_calls == []

    good_file = tmp_path / "secret_0600.json"
    good_file.write_text('{"bridge_url":"http://127.0.0.1:9000","token":"tok"}')
    os.chmod(good_file, 0o600)
    symlink_file = tmp_path / "secret_link.json"
    symlink_file.symlink_to(good_file)
    monkeypatch.setenv("RISE_INTERACT_BRIDGE_SECRET_FILE", str(symlink_file))
    worker = _make_worker(env, env_configs=dict(env_configs), proxy_host="127.0.0.1")
    with pytest.raises(RuntimeError):
        asyncio.run(worker.initialize(SimpleNamespace(), None, None))
    assert proxy_calls == []

    monkeypatch.setenv("RISE_INTERACT_BRIDGE_SECRET_FILE", str(good_file))
    worker = _make_worker(env, env_configs=dict(env_configs), proxy_host="127.0.0.1")
    asyncio.run(worker.initialize(SimpleNamespace(), None, None))
    assert proxy_calls == [("127.0.0.1", 45678)]


def test_cluster_pin_workers_to_nodes_uses_hard_node_affinity(monkeypatch):
    env = _load_target_modules(monkeypatch)
    monkeypatch.setattr(env.ray, "get", lambda ref: ref)

    def _run_cluster(pin_workers: bool):
        captured_options = []

        class _FakeActor:
            def __init__(self):
                self.get_master_addr_and_port = SimpleNamespace(
                    remote=lambda: ("10.0.0.10", 29500)
                )

        class _FakeWorkerCls:
            __ray_metadata__ = SimpleNamespace(modified_class=object)

            @staticmethod
            def options(**worker_options):
                captured_options.append(worker_options)

                def _remote(worker_config=None):
                    return _FakeActor()

                return SimpleNamespace(remote=_remote)

        rm = SimpleNamespace(
            strict_node_placement=True,
            num_nodes=2,
            allocate_placement_group=lambda device_mapping, world_size: [
                [
                    {
                        "node_rank": 0,
                        "gpu_rank": None,
                        "placement_group": "pg-0",
                        "ray_address": "127.0.0.1:6379",
                        "node_id": "node-head",
                    }
                ],
                [
                    {
                        "node_rank": 1,
                        "gpu_rank": None,
                        "placement_group": "pg-1",
                        "ray_address": "127.0.0.1:6379",
                        "node_id": "node-worker-1",
                    }
                ],
            ],
        )

        cluster = env.cluster_mod.Cluster.__new__(env.cluster_mod.Cluster)
        cluster.cluster_name = "train_env"
        cluster.worker_cls = _FakeWorkerCls
        cluster.resource_manager = rm
        cluster.placement_groups = None
        cluster.worker_config = SimpleNamespace(
            device_mapping=None,
            world_size=2,
            system_envs={},
            max_concurrency=1,
            resource_placement_groups=None,
            pin_workers_to_nodes=pin_workers,
        )
        cluster.workers = []
        cluster.rank2placement_groups = {}
        cluster.master_addr = None
        cluster.master_port = None
        cluster.world_size = 2
        cluster._create_workers()
        return captured_options

    pinned = _run_cluster(pin_workers=True)
    assert len(pinned) == 2
    assert isinstance(pinned[0]["scheduling_strategy"], env.node_affinity_cls)
    assert pinned[0]["scheduling_strategy"].node_id == "node-head"
    assert pinned[0]["scheduling_strategy"].soft is False
    assert isinstance(pinned[1]["scheduling_strategy"], env.node_affinity_cls)
    assert pinned[1]["scheduling_strategy"].node_id == "node-worker-1"
    assert pinned[1]["scheduling_strategy"].soft is False

    unpinned = _run_cluster(pin_workers=False)
    assert isinstance(unpinned[0]["scheduling_strategy"], env.pg_strategy_cls)
    assert unpinned[0]["scheduling_strategy"].placement_group == "pg-0"


def test_executor_pool_injection_and_fallback_stop_cleanup(monkeypatch):
    env = _load_target_modules(monkeypatch)
    monkeypatch.delenv("RISE_INTERACT_BRIDGE_SECRET_FILE", raising=False)

    received_executors = []

    class _PoolAwareEnvManager:
        def __init__(
            self,
            worker_config,
            pipeline_config,
            env_config,
            tokenizer,
            processor,
            generate_scheduler,
            output_queue,
            thread_lock,
            mode,
            extra_data_provider,
            executor_pool=None,
        ):
            received_executors.append(executor_pool)

        def stop(self):
            pass

    _patch_worker_init_deps(monkeypatch, env, _PoolAwareEnvManager)
    env_configs = {
        i: {"env_manager_cls": "fake.PoolAware", "env_type": "rise_interact"} for i in range(2)
    }
    worker = _make_worker(env, env_configs=env_configs)
    asyncio.run(worker.initialize(SimpleNamespace(), None, None))

    assert len(received_executors) == 2
    assert isinstance(received_executors[0], ThreadPoolExecutor)
    assert received_executors[0] is received_executors[1]
    assert received_executors[0]._max_workers == 8

    pool_ref = received_executors[0]
    asyncio.run(worker.stop())
    assert pool_ref._shutdown is True
    assert worker._proxy_executor is None

    received_kwargs = []

    class _LegacyEnvManager:
        def __init__(self, **kwargs):
            received_kwargs.append(kwargs)

        def stop(self):
            pass

    _patch_worker_init_deps(monkeypatch, env, _LegacyEnvManager)
    legacy_worker = _make_worker(
        env,
        env_configs={0: {"env_manager_cls": "fake.Legacy", "env_type": "rise_interact"}},
    )
    asyncio.run(legacy_worker.initialize(SimpleNamespace(), None, None))
    assert "executor_pool" not in received_kwargs[0]
    assert legacy_worker._proxy_executor is None


def test_stop_does_not_deadlock_active_run_rollout_loop(monkeypatch):
    env = _load_target_modules(monkeypatch)
    entered = threading.Event()
    release = threading.Event()
    events = []

    class _BlockingEnvManager:
        def run_rollout_loop(self, data_proto):
            entered.set()
            assert release.wait(timeout=5.0)
            events.append("rollout_exit")

        def stop(self):
            events.append("env_stop")

    class _SpyProxyServer:
        def stop(self, timeout=5):
            events.append("proxy_stop")

    worker = _make_worker(env, env_configs={0: {"env_manager_cls": "fake.Blocking"}})
    worker.env_managers = {0: _BlockingEnvManager()}
    worker.proxy_server = _SpyProxyServer()
    proxy_executor = ThreadPoolExecutor(max_workers=8)
    worker._proxy_executor = proxy_executor

    async def _scenario():
        rollout_task = asyncio.create_task(worker.run_rollout_loop(seed=7))
        deadline = asyncio.get_running_loop().time() + 2.0
        while not entered.is_set():
            assert asyncio.get_running_loop().time() < deadline
            await asyncio.sleep(0.01)

        # Simulate RolloutScheduler.shutdown order: stop() -> queue.shutdown() -> router.shutdown() -> await rollout_task
        await asyncio.wait_for(worker.stop(), timeout=1.0)
        assert events == ["env_stop", "proxy_stop"]
        assert not rollout_task.done()
        assert proxy_executor._shutdown is False

        release.set()
        await asyncio.wait_for(rollout_task, timeout=2.0)
        assert events == ["env_stop", "proxy_stop", "rollout_exit"]
        assert proxy_executor._shutdown is True
        assert worker._proxy_executor is None

    asyncio.run(_scenario())


def test_lifecycle_lock_decoupled_from_thread_lock_and_single_shutdown(monkeypatch):
    env = _load_target_modules(monkeypatch)
    entered = threading.Event()
    release = threading.Event()
    shutdown_count = {"count": 0}

    class _CountingExecutor(ThreadPoolExecutor):
        def shutdown(self, wait=True, *, cancel_futures=False):
            shutdown_count["count"] += 1
            super().shutdown(wait=wait, cancel_futures=cancel_futures)

    class _BlockingEnvManager:
        def run_rollout_loop(self, data_proto):
            entered.set()
            assert release.wait(timeout=5.0)

        def stop(self):
            pass

    worker = _make_worker(env, env_configs={0: {"env_manager_cls": "fake.Blocking"}})
    assert worker._lifecycle_lock is not worker.thread_lock
    worker.env_managers = {0: _BlockingEnvManager()}
    proxy_executor = _CountingExecutor(max_workers=2)
    worker._proxy_executor = proxy_executor

    # Hold worker.thread_lock on another thread: run_rollout_loop and stop must still progress.
    with worker.thread_lock:
        async def _scenario():
            rollout_task = asyncio.create_task(worker.run_rollout_loop(seed=1))
            deadline = asyncio.get_running_loop().time() + 2.0
            while not entered.is_set():
                assert asyncio.get_running_loop().time() < deadline
                await asyncio.sleep(0.01)

            await asyncio.wait_for(worker.stop(), timeout=1.0)
            assert shutdown_count["count"] == 0

            release.set()
            await asyncio.wait_for(rollout_task, timeout=2.0)
            assert shutdown_count["count"] == 1
            await asyncio.wait_for(worker.stop(), timeout=1.0)
            assert shutdown_count["count"] == 1

        asyncio.run(_scenario())
