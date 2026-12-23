import asyncio
import importlib
import importlib.util
import sys
import types
import weakref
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
    for mod in ("torch", "ray", "httpx", "transformers", "gem"):
        try:
            importlib.import_module(mod)
        except ImportError:
            return False
    return True


class _FakeDataProto:
    def __init__(self, batch=None, non_tensor_batch=None, meta_info=None):
        self.batch = dict(batch or {})
        self.non_tensor_batch = dict(non_tensor_batch or {})
        self.meta_info = dict(meta_info or {})

    def repeat(self, repeat_times: int):
        return _FakeDataProto(
            batch=dict(self.batch),
            non_tensor_batch=dict(self.non_tensor_batch),
            meta_info=dict(self.meta_info),
        )


class _FakeTensor:
    def __init__(self, data):
        self.data = data
        self.shape = (len(data),) if isinstance(data, list) else ()

    def size(self, dim: int = 0):
        return self.shape[dim]


class _FakeRemoteMethod:
    def __init__(self, fn):
        self._fn = fn

    def remote(self, *args, **kwargs):
        return self._fn(*args, **kwargs)


class _FakeWorker:
    def __init__(self, dp_rank: int, gate: asyncio.Event | None = None):
        self.dp_rank = dp_rank
        self.gate = gate
        self.generated_payloads = []
        self.aborted_calls = []
        self.generate_request = _FakeRemoteMethod(self._generate_request)
        self.abort_requests = _FakeRemoteMethod(self._abort_requests)

    async def _generate_request(self, payload):
        self.generated_payloads.append(payload)
        if self.gate is not None:
            await self.gate.wait()
        return {"dp_rank": self.dp_rank, "finish_reasons": ["stop"]}

    async def _abort_requests(self, request_ids):
        self.aborted_calls.append(list(request_ids))


class _FakeBaseLLMProxy:
    def __init__(self, generate_scheduler, llm_proxy_config=None, tokenizer=None, env=None):
        self.generate_scheduler = generate_scheduler
        self.llm_proxy_config = llm_proxy_config
        self.tokenizer = tokenizer
        self.env = env


class _FakeActorHandle:
    pass


class _FakeLogger:
    def info(self, *args, **kwargs):
        pass

    def debug(self, *args, **kwargs):
        pass

    def warning(self, *args, **kwargs):
        pass

    def error(self, *args, **kwargs):
        pass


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
            base_config_mod=importlib.import_module("roll.configs.base_config"),
            router_mod=importlib.import_module("roll.distributed.scheduler.router"),
            rollout_scheduler_mod=importlib.import_module("roll.distributed.scheduler.rollout_scheduler"),
            policy_proxy_mod=importlib.import_module("roll.pipeline.agentic.llm_proxy.policy_proxy"),
            data_proto_cls=importlib.import_module("roll.distributed.scheduler.protocol").DataProto,
            tensor_fn=importlib.import_module("torch").tensor,
        )

    fake_ray_actor = _make_stub_module("ray.actor", ActorHandle=_FakeActorHandle)
    fake_ray_util = _make_stub_module("ray.util")
    fake_sched_mod = _make_stub_module(
        "ray.util.scheduling_strategies",
        NodeAffinitySchedulingStrategy=lambda node_id, soft=False: SimpleNamespace(
            node_id=node_id, soft=soft
        ),
    )
    fake_ray_private = _make_stub_module("ray._private", profiling=SimpleNamespace())
    fake_ray = _make_stub_module(
        "ray",
        actor=fake_ray_actor,
        util=fake_ray_util,
        _private=fake_ray_private,
        get=lambda x: x,
        get_runtime_context=lambda: SimpleNamespace(get_node_id=lambda: "node-0"),
        remote=lambda cls: cls,
    )

    fake_nn_rnn = _make_stub_module(
        "torch.nn.utils.rnn",
        pad_sequence=lambda seqs, batch_first=True, padding_value=0: _FakeTensor(
            [s.data for s in seqs]
        ),
    )
    fake_nn_utils = _make_stub_module("torch.nn.utils", rnn=fake_nn_rnn)
    fake_nn = _make_stub_module("torch.nn", utils=fake_nn_utils)
    fake_torch = _make_stub_module(
        "torch",
        Tensor=_FakeTensor,
        long=int,
        tensor=lambda data, dtype=None: _FakeTensor(list(data)),
        nn=fake_nn,
    )

    fake_roll_pkg = _make_stub_module("roll")
    fake_utils_pkg = _make_stub_module("roll.utils")
    fake_configs_pkg = _make_stub_module("roll.configs")
    fake_dist_pkg = _make_stub_module("roll.distributed")
    fake_exec_pkg = _make_stub_module("roll.distributed.executor")
    fake_sched_pkg = _make_stub_module("roll.distributed.scheduler")
    fake_pipeline_pkg = _make_stub_module("roll.pipeline")
    fake_agentic_pkg = _make_stub_module("roll.pipeline.agentic")

    stubs = {
        "ray": fake_ray,
        "ray.actor": fake_ray_actor,
        "ray.util": fake_ray_util,
        "ray.util.scheduling_strategies": fake_sched_mod,
        "ray._private": fake_ray_private,
        "torch": fake_torch,
        "torch.nn": fake_nn,
        "torch.nn.utils": fake_nn_utils,
        "torch.nn.utils.rnn": fake_nn_rnn,
        "tqdm": _make_stub_module("tqdm", tqdm=lambda x=None, **kw: x),
        "roll": fake_roll_pkg,
        "roll.platforms": _make_stub_module("roll.platforms", current_platform=_FakePlatform()),
        "roll.utils": fake_utils_pkg,
        "roll.utils.logging": _make_stub_module("roll.utils.logging", get_logger=lambda: _FakeLogger()),
        "roll.utils.config_utils": _make_stub_module(
            "roll.utils.config_utils",
            calculate_megatron_dp_size=lambda *a, **kw: 1,
            validate_megatron_batch_size=lambda *a, **kw: None,
        ),
        "roll.utils.checkpoint_manager": _make_stub_module(
            "roll.utils.checkpoint_manager",
            download_model=lambda path, *a, **kw: path,
        ),
        "roll.utils.import_utils": _make_stub_module(
            "roll.utils.import_utils",
            safe_import_class=lambda *a, **kw: None,
        ),
        "roll.utils.telemetry": _make_stub_module(
            "roll.utils.telemetry",
            attach_trace_context=lambda *a, **kw: None,
            extract_trace_context=lambda *a, **kw: None,
            inject_trace_context=lambda *a, **kw: None,
            get_tracer=lambda *a, **kw: None,
        ),
        "roll.utils.functionals": _make_stub_module(
            "roll.utils.functionals",
            gather_unpadded_input_ids=lambda input_ids, attention_mask: [
                input_ids.data[0] if isinstance(input_ids, _FakeTensor) else list(input_ids[0])
            ],
            append_to_dict=lambda dst, src: dst.update(src),
            concatenate_input_and_output=lambda input_ids, output_ids, num_return_sequences=1: output_ids,
            postprocess_generate=lambda prompts, output, **kw: _FakeDataProto(
                batch={"responses": output},
                meta_info=dict(prompts.meta_info),
            ),
        ),
        "roll.models": _make_stub_module("roll.models"),
        "roll.models.model_providers": _make_stub_module(
            "roll.models.model_providers",
            default_tokenizer_provider=lambda model_args=None: SimpleNamespace(
                eos_token_id=2, pad_token_id=0
            ),
        ),
        "roll.configs": fake_configs_pkg,
        "roll.configs.worker_config": _make_stub_module(
            "roll.configs.worker_config",
            WorkerConfig=type("WorkerConfig", (), {}),
            is_actor_infer_overlapping_with_any_cluster=lambda *a, **kw: False,
        ),
        "roll.distributed": fake_dist_pkg,
        "roll.distributed.executor": fake_exec_pkg,
        "roll.distributed.executor.cluster": _make_stub_module(
            "roll.distributed.executor.cluster",
            Cluster=type("Cluster", (), {}),
        ),
        "roll.distributed.executor.worker": _make_stub_module(
            "roll.distributed.executor.worker",
            Worker=type(
                "Worker",
                (),
                {"get_node_ip": staticmethod(lambda: "127.0.0.1"), "get_free_port": staticmethod(lambda: 8080)},
            ),
        ),
        "roll.distributed.scheduler": fake_sched_pkg,
        "roll.distributed.scheduler.protocol": _make_stub_module(
            "roll.distributed.scheduler.protocol",
            DataProto=_FakeDataProto,
        ),
        "roll.distributed.scheduler.rollout_mock_mixin": _make_stub_module(
            "roll.distributed.scheduler.rollout_mock_mixin",
            RolloutMockMixin=type("RolloutMockMixin", (), {"_init_rollout_mock": lambda self: None}),
        ),
        "roll.distributed.strategy": _make_stub_module("roll.distributed.strategy"),
        "roll.distributed.strategy.vllm_strategy": _make_stub_module(
            "roll.distributed.strategy.vllm_strategy",
            create_sampling_params_for_vllm=lambda config, collect_unfinished=False: dict(config),
        ),
        "roll.pipeline": fake_pipeline_pkg,
        "roll.pipeline.agentic": fake_agentic_pkg,
        "roll.pipeline.agentic.agentic_config": _make_stub_module(
            "roll.pipeline.agentic.agentic_config",
            EnvManagerConfig=type("EnvManagerConfig", (), {}),
            EnvMonitorConfig=type("EnvMonitorConfig", (), {}),
        ),
    }
    for name, mod in stubs.items():
        monkeypatch.setitem(sys.modules, name, mod)

    def _exec_module(mod_name: str, rel_path: str):
        spec = importlib.util.spec_from_file_location(mod_name, ROLL_ROOT / rel_path)
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, mod_name, module)
        spec.loader.exec_module(module)
        return module

    base_config_mod = _exec_module("roll.configs.base_config", "roll/configs/base_config.py")
    router_mod = _exec_module("roll.distributed.scheduler.router", "roll/distributed/scheduler/router.py")
    rollout_scheduler_mod = _exec_module(
        "roll.distributed.scheduler.rollout_scheduler",
        "roll/distributed/scheduler/rollout_scheduler.py",
    )
    fake_llm_proxy_pkg = _make_stub_module(
        "roll.pipeline.agentic.llm_proxy",
        BaseLLMProxy=_FakeBaseLLMProxy,
        register_llm_proxy=lambda name: (lambda cls: cls),
    )
    monkeypatch.setitem(sys.modules, "roll.pipeline.agentic.llm_proxy", fake_llm_proxy_pkg)
    policy_proxy_mod = _exec_module(
        "roll.pipeline.agentic.llm_proxy.policy_proxy",
        "roll/pipeline/agentic/llm_proxy/policy_proxy.py",
    )
    return SimpleNamespace(
        ray=fake_ray,
        base_config_mod=base_config_mod,
        router_mod=router_mod,
        rollout_scheduler_mod=rollout_scheduler_mod,
        policy_proxy_mod=policy_proxy_mod,
        data_proto_cls=_FakeDataProto,
        tensor_fn=lambda data: _FakeTensor(list(data)),
    )


class _FakeRouterManager:
    def __init__(self, dp_rank_to_node_rank=None):
        self.actor_cluster = SimpleNamespace(
            dp_rank_to_node_rank=lambda: dict(dp_rank_to_node_rank or {})
        )


def _make_env_router(mods, workers, dp_rank_to_node_rank, prefer_local_node=True):
    router_args = mods.base_config_mod.RouterArguments(
        router_name="EnvAffinityRouter",
        prefer_local_node=prefer_local_node,
    )
    router_manager = _FakeRouterManager(dp_rank_to_node_rank)
    router = mods.router_mod.EnvAffinityRouter(
        router_manager=router_manager,
        workers=workers,
        model_path="dummy",
        router_args=router_args,
    )
    return router, router_manager


def test_env_affinity_prefers_local_node_and_stays_sticky(monkeypatch):
    mods = _load_target_modules(monkeypatch)
    workers = [_FakeWorker(i) for i in range(4)]
    router, _router_manager = _make_env_router(
        mods,
        workers=workers,
        dp_rank_to_node_rank={0: 0, 1: 1, 2: 2, 3: 3},
        prefer_local_node=True,
    )

    monkeypatch.setattr(mods.router_mod.ray, "get", lambda ref: ref)
    async def _run():
        await router.initialize()
        res1 = await router.generate_request(payload={"turn": 1}, request_id="r1", uid=20, src_node_rank=2)
        res2 = await router.generate_request(payload={"turn": 2}, request_id="r2", uid=20, src_node_rank=0)
        res3 = await router.generate_request(payload={"turn": 3}, request_id="r3", uid=20)
        return res1, res2, res3

    res1, res2, res3 = asyncio.run(_run())
    assert res1["dp_rank"] == 2
    assert res2["dp_rank"] == 2
    assert res3["dp_rank"] == 2
    assert router.src_rank2_dp_rank[20] == 2


def test_env_affinity_overflows_when_local_rank_inactive(monkeypatch):
    mods = _load_target_modules(monkeypatch)
    workers = [_FakeWorker(i) for i in range(4)]
    router, _router_manager = _make_env_router(
        mods,
        workers=workers,
        dp_rank_to_node_rank={0: 0, 1: 1, 2: 2, 3: 3},
        prefer_local_node=True,
    )

    monkeypatch.setattr(mods.router_mod.ray, "get", lambda ref: ref)
    async def _run():
        await router.initialize()
        router.active_dp_ranks.discard(1)
        router.active_dp_ranks.discard(3)
        res = await router.generate_request(payload={"turn": 1}, request_id="r1", uid=11, src_node_rank=1)
        return res

    res = asyncio.run(_run())
    assert res["dp_rank"] in {0, 2}
    assert router.src_rank2_dp_rank[11] == res["dp_rank"]


def test_env_affinity_abort_requests_is_idempotent_and_discard_safe(monkeypatch):
    mods = _load_target_modules(monkeypatch)
    gate = asyncio.Event()
    workers = [_FakeWorker(i, gate=gate) for i in range(4)]
    router, _router_manager = _make_env_router(
        mods,
        workers=workers,
        dp_rank_to_node_rank={0: 0, 1: 1, 2: 2, 3: 3},
        prefer_local_node=True,
    )

    monkeypatch.setattr(mods.router_mod.ray, "get", lambda ref: ref)
    async def _run():
        await router.initialize()
        gen_task = asyncio.create_task(
            router.generate_request(payload={"turn": 1}, request_id="req-active", uid=20, src_node_rank=2)
        )
        while "req-active" not in router.running_requests[2]:
            await asyncio.sleep(0)

        await router.abort_requests(["req-active", "req-unknown", "req-already-aborted"], uid=20)
        await router.abort_requests(["req-active", "req-unknown", "req-already-aborted"], uid=20)

        # Simulate concurrent removal to verify finally uses .discard() instead of .remove().
        router.running_requests[2].discard("req-active")
        gate.set()
        await gen_task

        await router.abort_requests(["req-active"], uid=20)

    asyncio.run(_run())
    assert workers[2].aborted_calls == [["req-active"]]
    for idx in (0, 1, 3):
        assert workers[idx].aborted_calls == []
    assert "req-active" not in router.request_id_2_src_rank


def test_3arg_router_subclasses_and_default_control_slots_zero_preserved(monkeypatch):
    mods = _load_target_modules(monkeypatch)
    RouterArguments = mods.base_config_mod.RouterArguments
    RolloutScheduler = mods.rollout_scheduler_mod.RolloutScheduler
    RouterClient = mods.router_mod.RouterClient
    RouterManager = mods.router_mod.RouterManager
    RouterProxy = mods.router_mod.RouterProxy
    PromptAffinityRouter = mods.router_mod.PromptAffinityRouter
    SglangRouter = mods.router_mod.SglangRouter

    assert RouterArguments().router_control_slots == 0
    assert RouterArguments().prefer_local_node is False

    recorded_options = {}

    class _FakeRemoteActorClass:
        def __init__(self, target_cls):
            self.target_cls = target_cls

        def options(self, **kwargs):
            name = getattr(self.target_cls, "__name__", None)
            if name is None:
                meta = getattr(self.target_cls, "__ray_metadata__", None)
                name = getattr(meta, "class_name", str(self.target_cls))
            recorded_options[name] = dict(kwargs)
            return SimpleNamespace(remote=lambda *a, **kw: SimpleNamespace(cls=self.target_cls, args=a, kwargs=kw))

    monkeypatch.setattr(mods.rollout_scheduler_mod.ray, "remote", lambda cls: _FakeRemoteActorClass(cls))
    monkeypatch.setattr(
        mods.rollout_scheduler_mod.ray,
        "get_runtime_context",
        lambda: SimpleNamespace(get_node_id=lambda: "head-node-id"),
    )
    monkeypatch.setattr(
        mods.rollout_scheduler_mod,
        "GroupQueueManager",
        _FakeRemoteActorClass(mods.rollout_scheduler_mod.GroupQueueManager),
    )
    monkeypatch.setattr(mods.rollout_scheduler_mod, "Cluster", lambda **kw: SimpleNamespace(**kw))

    def _build_scheduler(router_control_slots: int, world_size: int, max_env_num_per_worker: int):
        recorded_options.clear()
        cfg = SimpleNamespace(
            router_args=RouterArguments(
                router_name="EnvAffinityRouter",
                router_control_slots=router_control_slots,
            ),
            num_gpus_per_node=4,
        )
        env_cfg = SimpleNamespace(
            name="env_mgr",
            world_size=world_size,
            max_env_num_per_worker=max_env_num_per_worker,
            worker_cls=object,
        )
        RolloutScheduler(cfg, env_cfg, resource_manager=None, infer_cluster=None, mode="train")
        return recorded_options["RouterManager"]["max_concurrency"]

    assert _build_scheduler(router_control_slots=0, world_size=2, max_env_num_per_worker=4) == 9
    assert _build_scheduler(router_control_slots=16, world_size=2, max_env_num_per_worker=4) == 256
    assert _build_scheduler(router_control_slots=16, world_size=75, max_env_num_per_worker=4) == 316

    class _ThreeArgProxy(RouterProxy):
        def __init__(self):
            self.calls = []

        async def generate_request(self, payload, request_id, uid):
            self.calls.append(("async", request_id, uid))
            return {"finish_reasons": ["stop"], "output_token_ids": [[1]], "output_logprobs": [[0.0]]}

        def generate_request_sync(self, payload, request_id, uid):
            self.calls.append(("sync", request_id, uid))
            return {"finish_reasons": ["stop"], "output_token_ids": [[1]], "output_logprobs": [[0.0]]}

        async def on_send_request(self, request_id):
            return True

        async def on_request_routed(self, request_id):
            pass

        def on_send_request_sync(self, request_id):
            return True

        def on_request_routed_sync(self, request_id):
            pass

    proxy = _ThreeArgProxy()
    client = RouterClient(proxy, {"strategy_name": "vllm", "eos_token_id": 2, "pad_token_id": 0})
    req_data = {
        "input_ids": mods.tensor_fn([[1, 2]]),
        "attention_mask": mods.tensor_fn([[1, 1]]),
    }
    req_meta = {
        "generation_config": {
            "num_return_sequences": 1,
            "max_new_tokens": 4,
            "temperature": 1.0,
            "top_p": 1.0,
            "top_k": -1,
            "repetition_penalty": 1.0,
            "stop_strings": None,
        }
    }
    if hasattr(mods.data_proto_cls, "from_single_dict"):
        req = mods.data_proto_cls.from_single_dict(req_data, meta_info=req_meta)
    else:
        req = mods.data_proto_cls(batch=req_data, meta_info=req_meta)
    asyncio.run(client.generate_request(req, request_id="rid-a", uid=7))
    client.generate_request_sync(req, request_id="rid-s", uid=7)
    assert proxy.calls == [("async", "rid-a", 7), ("sync", "rid-s", 7)]

    # PromptAffinityRouter and SglangRouter remain compatible with 3-arg calls and src_node_rank=None.
    workers = [_FakeWorker(0)]
    rm = _FakeRouterManager()
    prompt_router = PromptAffinityRouter(
        router_manager=rm,
        workers=workers,
        model_path="dummy",
        router_args=RouterArguments(router_name="PromptAffinityRouter", max_running_requests=4),
    )
    sglang_router = SglangRouter(
        router_manager=rm,
        workers=workers,
        model_path="dummy",
        router_args=RouterArguments(router_name="SglangRouter"),
    )

    class _ThreeArgRouter:
        def __init__(self):
            self.calls = []

        async def generate_request(self, payload, request_id, uid):
            self.calls.append((request_id, uid))
            return {"ok": True}

    manager = object.__new__(RouterManager)
    manager.router = _ThreeArgRouter()

    async def _run_routers():
        await prompt_router.initialize()
        p_res = await prompt_router.generate_request(
            payload={"sampling_params": {"n": 1}},
            request_id="pr-1",
            uid=5,
            src_node_rank=None,
        )
        m_res = await manager.generate_request(payload={}, request_id="mr-1", uid=5, src_node_rank=None)
        with pytest.raises(RuntimeError):
            await sglang_router.generate_request(payload={}, request_id="sr-1", uid=5, src_node_rank=None)
        return p_res, m_res

    p_res, m_res = asyncio.run(_run_routers())
    assert p_res["dp_rank"] == 0
    assert m_res == {"ok": True}
    assert manager.router.calls == [("mr-1", 5)]


def test_policy_proxy_plumbs_request_id_src_node_rank_and_abort(monkeypatch):
    mods = _load_target_modules(monkeypatch)
    calls = []

    class _FakeRouterClient:
        def generate_request_sync(self, req, request_id, uid, **kwargs):
            calls.append(("generate", request_id, uid, dict(kwargs)))
            return None

        def abort_requests_sync(self, request_ids, uid):
            calls.append(("abort", list(request_ids), uid))
            return "aborted"

    monkeypatch.setattr(
        mods.router_mod.RouterManager,
        "create_client_sync",
        classmethod(lambda cls, scheduler: _FakeRouterClient()),
    )

    proxy = mods.policy_proxy_mod.PolicyProxy(
        generate_scheduler=SimpleNamespace(),
        llm_proxy_config=None,
        tokenizer=None,
        env=None,
    )
    lm_input = mods.data_proto_cls(
        meta_info={"src_rank": 9, "request_id": "req-99", "src_node_rank": 3}
    )
    proxy.generate(messages=[], lm_input=lm_input, generation_config={"max_new_tokens": 8})
    assert "request_id" not in lm_input.meta_info
    assert "src_node_rank" not in lm_input.meta_info
    assert "src_rank" not in lm_input.meta_info

    lm_input_legacy = mods.data_proto_cls(meta_info={"src_rank": 4})
    proxy.generate(messages=[], lm_input=lm_input_legacy, generation_config={"max_new_tokens": 8})

    result = proxy.abort_requests(["req-99"], uid=9)
    assert result == "aborted"
    assert calls == [
        ("generate", "req-99", 9, {"src_node_rank": 3}),
        ("generate", None, 4, {}),
        ("abort", ["req-99"], 9),
    ]


def test_proxy_layers_forward_src_node_rank_conditionally_and_abort(monkeypatch):
    mods = _load_target_modules(monkeypatch)
    InprocProxy = mods.router_mod.InprocProxy
    RayProxy = mods.router_mod.RayProxy
    SglangProxy = mods.router_mod.SglangProxy
    RouterClient = mods.router_mod.RouterClient

    inproc_calls = []

    class _FakeInprocManager:
        async def generate_request(self, payload, request_id, uid, **kwargs):
            inproc_calls.append(("gen", request_id, uid, dict(kwargs)))
            return {"ok": True}

        async def abort_requests(self, request_ids, uid):
            inproc_calls.append(("abort", list(request_ids), uid))
            return "inproc-aborted"

    ray_calls = []

    class _FakeRayManager:
        generate_request = _FakeRemoteMethod(
            lambda payload, request_id, uid, **kwargs: ray_calls.append(
                ("gen", request_id, uid, dict(kwargs))
            )
            or {"ok": True}
        )
        abort_requests = _FakeRemoteMethod(
            lambda request_ids, uid: ray_calls.append(("abort", list(request_ids), uid))
            or "ray-aborted"
        )

    monkeypatch.setattr(mods.router_mod.ray, "get", lambda ref: ref)
    async def _run():
        inproc = InprocProxy(_FakeInprocManager())
        await inproc.generate_request({}, "i1", 1)
        await inproc.generate_request({}, "i2", 1, src_node_rank=2)
        assert await inproc.abort_requests(["i2"], 1) == "inproc-aborted"

        ray_proxy = RayProxy(_FakeRayManager())
        # Sync methods wrap return value via ray.get; stub async handle via coroutine.
        async def _async_gen(payload, request_id, uid, **kwargs):
            ray_calls.append(("gen-async", request_id, uid, dict(kwargs)))
            return {"ok": True}

        async def _async_abort(request_ids, uid):
            ray_calls.append(("abort-async", list(request_ids), uid))
            return "ray-aborted-async"

        ray_proxy_async = RayProxy(
            SimpleNamespace(
                generate_request=_FakeRemoteMethod(_async_gen),
                abort_requests=_FakeRemoteMethod(_async_abort),
            )
        )
        await ray_proxy_async.generate_request({}, "r1", 2)
        await ray_proxy_async.generate_request({}, "r2", 2, src_node_rank=3)
        assert await ray_proxy_async.abort_requests(["r2"], 2) == "ray-aborted-async"

        ray_proxy.generate_request_sync({}, "rs1", 3)
        ray_proxy.generate_request_sync({}, "rs2", 3, src_node_rank=1)
        assert ray_proxy.abort_requests_sync(["rs2"], 3) == "ray-aborted"

        # SglangProxy delegates abort_requests[_sync] to wrapped proxy and accepts src_node_rank.
        sglang_meta = {"router_ip": "127.0.0.1", "router_port": 8080, "worker_urls": []}
        sglang_proxy = SglangProxy(ray_proxy, sglang_meta)
        sglang_proxy_async = SglangProxy(ray_proxy_async, sglang_meta)
        assert await sglang_proxy_async.abort_requests(["s1"], 4) == "ray-aborted-async"
        assert sglang_proxy.abort_requests_sync(["s2"], 4) == "ray-aborted"

        client = RouterClient(
            ray_proxy,
            {"strategy_name": "vllm", "eos_token_id": 2, "pad_token_id": 0},
        )
        client_async = RouterClient(
            ray_proxy_async,
            {"strategy_name": "vllm", "eos_token_id": 2, "pad_token_id": 0},
        )
        assert await client_async.abort_requests(["c1"], 5) == "ray-aborted-async"
        assert client.abort_requests_sync(["c2"], 5) == "ray-aborted"

        # Verify SglangProxy accepts src_node_rank on both async and sync generate_request.
        fake_resp = SimpleNamespace(
            is_success=True,
            json=lambda: {"text": "ok"},
        )
        fake_sglang_strategy = _make_stub_module(
            "roll.distributed.strategy.sglang_strategy",
            postprocess_generate=lambda resp: {"resp": resp},
        )
        monkeypatch.setitem(sys.modules, "roll.distributed.strategy.sglang_strategy", fake_sglang_strategy)

        async def _fake_post(url, json):
            return fake_resp

        sglang_proxy.client = SimpleNamespace(post=_fake_post)
        sglang_proxy.client_sync = SimpleNamespace(post=lambda url, json: fake_resp)
        assert await sglang_proxy.generate_request({}, "sg1", 6, src_node_rank=2) == {"resp": [{"text": "ok"}]}
        assert sglang_proxy.generate_request_sync({}, "sg2", 6, src_node_rank=2) == {"resp": [{"text": "ok"}]}

    asyncio.run(_run())
    assert inproc_calls == [
        ("gen", "i1", 1, {}),
        ("gen", "i2", 1, {"src_node_rank": 2}),
        ("abort", ["i2"], 1),
    ]
    assert ray_calls == [
        ("gen-async", "r1", 2, {}),
        ("gen-async", "r2", 2, {"src_node_rank": 3}),
        ("abort-async", ["r2"], 2),
        ("gen", "rs1", 3, {}),
        ("gen", "rs2", 3, {"src_node_rank": 1}),
        ("abort", ["rs2"], 3),
        ("abort-async", ["s1"], 4),
        ("abort", ["s2"], 4),
        ("abort-async", ["c1"], 5),
        ("abort", ["c2"], 5),
    ]


def test_env_affinity_abort_requests_retries_after_rpc_failure(monkeypatch):
    mods = _load_target_modules(monkeypatch)
    gate = asyncio.Event()
    workers = [_FakeWorker(i, gate=gate) for i in range(4)]

    # Fail first abort RPC on rank 2, succeed on retry; rank 0 succeeds immediately.
    rank2_attempts = {"count": 0}

    async def _flaky_abort(request_ids):
        rank2_attempts["count"] += 1
        workers[2].aborted_calls.append(list(request_ids))
        if rank2_attempts["count"] == 1:
            raise RuntimeError("transient abort RPC failure")

    workers[2].abort_requests = _FakeRemoteMethod(_flaky_abort)
    router, _router_manager = _make_env_router(
        mods,
        workers=workers,
        dp_rank_to_node_rank={0: 0, 1: 1, 2: 2, 3: 3},
        prefer_local_node=True,
    )

    monkeypatch.setattr(mods.router_mod.ray, "get", lambda ref: ref)
    async def _run():
        await router.initialize()
        task0 = asyncio.create_task(
            router.generate_request(payload={"turn": 1}, request_id="req-0", uid=10, src_node_rank=0)
        )
        task2 = asyncio.create_task(
            router.generate_request(payload={"turn": 1}, request_id="req-2", uid=20, src_node_rank=2)
        )
        while "req-0" not in router.running_requests[0] or "req-2" not in router.running_requests[2]:
            await asyncio.sleep(0)

        with pytest.raises(RuntimeError, match="transient abort RPC failure"):
            await router.abort_requests(["req-0", "req-2"], uid=None)

        # Rank 0 stayed marked aborted; rank 2 was rolled back so retry re-dispatches only rank 2.
        await router.abort_requests(["req-0", "req-2"], uid=None)

        gate.set()
        await asyncio.gather(task0, task2)

    asyncio.run(_run())
    assert workers[0].aborted_calls == [["req-0"]]
    assert workers[2].aborted_calls == [["req-2"], ["req-2"]]
    assert "req-0" not in router.aborted_requests
    assert "req-2" not in router.aborted_requests


def test_env_affinity_abort_requests_locks_state_but_releases_during_rpc(monkeypatch):
    mods = _load_target_modules(monkeypatch)
    gen_gate = asyncio.Event()
    rpc_entered = asyncio.Event()
    rpc_release = asyncio.Event()
    lock_held_during_rpc = {"value": None}
    lock_held_during_rollback = {"value": None}

    workers = [_FakeWorker(i, gate=gen_gate) for i in range(2)]
    router, _router_manager = _make_env_router(
        mods,
        workers=workers,
        dp_rank_to_node_rank={0: 0, 1: 1},
        prefer_local_node=True,
    )

    class _TrackingLock:
        def __init__(self, real_lock):
            self._real = real_lock
            self.held = False
            self.enter_count = 0

        async def __aenter__(self):
            await self._real.__aenter__()
            self.held = True
            self.enter_count += 1
            return self

        async def __aexit__(self, exc_type, exc, tb):
            self.held = False
            return await self._real.__aexit__(exc_type, exc, tb)

        def locked(self):
            return self._real.locked()

    async def _slow_failing_abort(request_ids):
        lock_held_during_rpc["value"] = router.routing_lock.locked()
        rpc_entered.set()
        await rpc_release.wait()
        workers[0].aborted_calls.append(list(request_ids))
        raise RuntimeError("abort boom")

    workers[0].abort_requests = _FakeRemoteMethod(_slow_failing_abort)

    monkeypatch.setattr(mods.router_mod.ray, "get", lambda ref: ref)
    async def _run():
        await router.initialize()
        tracking_lock = _TrackingLock(router.routing_lock)
        router.routing_lock = tracking_lock

        gen_task = asyncio.create_task(
            router.generate_request(payload={"turn": 1}, request_id="req-lock", uid=1, src_node_rank=0)
        )
        while "req-lock" not in router.running_requests[0]:
            await asyncio.sleep(0)

        # Hold routing_lock to simulate an active shrink/rebalance mutation.
        async with tracking_lock:
            before_enter = tracking_lock.enter_count
            abort_task = asyncio.create_task(router.abort_requests(["req-lock"], uid=1))
            await asyncio.sleep(0.02)
            assert not abort_task.done()
            assert workers[0].aborted_calls == []

        await asyncio.wait_for(rpc_entered.wait(), timeout=2.0)
        assert lock_held_during_rpc["value"] is False
        assert tracking_lock.enter_count >= before_enter + 1

        # Concurrent rebalance/shrink sees routing_lock unlocked while RPC is in flight.
        async with tracking_lock:
            enter_before_release = tracking_lock.enter_count
            rpc_release.set()
            await asyncio.sleep(0.02)
            assert not abort_task.done()
            assert "req-lock" in router.aborted_requests
            lock_held_during_rollback["value"] = tracking_lock.locked()

        with pytest.raises(RuntimeError, match="abort boom"):
            await asyncio.wait_for(abort_task, timeout=2.0)

        assert lock_held_during_rollback["value"] is True
        assert tracking_lock.enter_count >= enter_before_release + 1
        assert "req-lock" not in router.aborted_requests

        gen_gate.set()
        await gen_task

    asyncio.run(_run())
