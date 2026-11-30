"""Adapter-presence checks in the vLLM strategy, without building an engine.

The strategy module imports ray, vllm, and torch.distributed at import time, so
these tests load only the admission methods out of the source with ``ast`` and
bind them to a fake strategy, the same way ``test_lora_admission_completion.py``
exercises the LoRA admission boundary. Everything the methods call is real
except ``self.model``: the receipt helpers are ``roll.utils.adapter_init``.

What is being pinned: a run that declared an adapter must never reach vLLM's
base-model fallback, and a run that did not must behave exactly as before.
"""
import ast
import asyncio
import fcntl
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from roll.utils.adapter_init import AdapterInitError, read_init_receipt, write_init_receipt


ROOT = Path(__file__).parents[3]
SOURCE = ROOT / "roll/distributed/strategy/vllm_strategy.py"

_METHODS = (
    "_requires_adapter",
    "_init_receipt_path",
    "_admit_lora_request",
    "_record_adapter_admission",
    "_generate_with_beam_search",
)
_MODULE_FUNCTIONS = ("_adapter_tensor_count",)


class _LoRARequest:
    def __init__(self, **kwargs):
        for key, value in kwargs.items():
            setattr(self, key, value)


class _RecordingLogger:
    def __init__(self):
        self.warnings = []
        self.infos = []

    def warning(self, message):
        self.warnings.append(message)

    def info(self, message):
        self.infos.append(message)


class _Model:
    """Stands in for vLLM's ``list_loras`` coroutine."""

    def __init__(self, lora_int_ids):
        self.lora_int_ids = list(lora_int_ids)
        self.list_calls = 0

    async def list_loras(self):
        self.list_calls += 1
        return list(self.lora_int_ids)


def _load(namespace):
    source = SOURCE.read_text()
    tree = ast.parse(source)
    strategy = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "VllmStrategy")
    functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    definitions = []
    for name in _METHODS:
        method = next(node for node in strategy.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                      and node.name == name)
        method.decorator_list = []
        definitions.append(method)
    for name in _MODULE_FUNCTIONS:
        definitions.append(functions[name])
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    module = ast.fix_missing_locations(ast.Module(body=[future, *definitions], type_ignores=[]))
    exec(compile(module, str(SOURCE), "exec"), namespace)
    return namespace


class _Writes:
    """Real receipt writer with a call counter, so "write once" is observable."""

    def __init__(self):
        self.calls = []

    def __call__(self, path, **kwargs):
        self.calls.append(kwargs)
        return write_init_receipt(path, **kwargs)


def _namespace():
    logger = _RecordingLogger()
    writes = _Writes()
    namespace = {
        "AdapterInitError": AdapterInitError,
        "LoRARequest": _LoRARequest,
        "fcntl": fcntl,
        "read_init_receipt": read_init_receipt,
        "write_init_receipt": writes,
        "logger": logger,
        "os": __import__("os"),
    }
    _load(namespace)
    namespace["writes"] = writes
    namespace["logger"] = logger
    return namespace


def _strategy(namespace, tmp_path, *, is_lora=True, adapter_path="/pkg/default", receipt="default",
              lora_int_ids=(), rank=0, model_args_fields=("adapter_name_or_path", "init_receipt_path")):
    values = {"adapter_name_or_path": adapter_path}
    if receipt == "default":
        values["init_receipt_path"] = str(tmp_path / "init_receipt.json")
    elif receipt is not None:
        values["init_receipt_path"] = receipt
    model_args = SimpleNamespace(**{name: value for name, value in values.items() if name in model_args_fields})
    strategy = SimpleNamespace(
        is_lora=is_lora,
        worker_config=SimpleNamespace(model_args=model_args),
        worker=SimpleNamespace(rank=rank, pipeline_config=SimpleNamespace(output_dir=str(tmp_path))),
        model=_Model(lora_int_ids),
        _admission_recorded=False,
    )
    for name in (*_METHODS,):
        setattr(strategy, name, namespace[name].__get__(strategy))
    return strategy


def _write_receipt(tmp_path, **overrides):
    kwargs = dict(
        adapter_path=tmp_path / "pkg" / "default",
        layout_manifest_sha256="a" * 64,
        rank_records=[
            {"rank": 0, "keys_loaded": 336, "state_digest": "b" * 64},
            {"rank": 1, "keys_loaded": 336, "state_digest": "c" * 64},
        ],
        optimizer_masters=None,
        vllm_admission=None,
    )
    kwargs.update(overrides)
    return write_init_receipt(tmp_path / "init_receipt.json", **kwargs)


# --- refusals --------------------------------------------------------------


def test_required_adapter_absent_from_vllm_refuses_generation(tmp_path):
    namespace = _namespace()
    strategy = _strategy(namespace, tmp_path)
    with pytest.raises(AdapterInitError) as caught:
        asyncio.run(strategy._admit_lora_request())
    message = str(caught.value)
    assert "no adapter is registered in vLLM before the first generation" in message
    assert "/pkg/default" in message
    assert namespace["writes"].calls == []
    assert not (tmp_path / "init_receipt.json").exists()


def test_required_adapter_is_a_config_claim_not_only_a_lora_engine(tmp_path):
    # is_lora alone means "an adapter may arrive"; the declared adapter path is
    # what makes its absence from vLLM a failure.
    namespace = _namespace()
    strategy = _strategy(namespace, tmp_path, adapter_path=None, is_lora=True)
    assert asyncio.run(strategy._admit_lora_request()) is None
    strategy = _strategy(namespace, tmp_path, adapter_path="/pkg/default", is_lora=False)
    assert asyncio.run(strategy._admit_lora_request()) is None
    assert strategy.model.list_calls == 0


def test_more_than_one_adapter_refuses_generation(tmp_path):
    # list_loras() reports ids only, so with several registered there is no way
    # to tell which one this run's adapter is; picking one would score another
    # policy silently.
    _write_receipt(tmp_path)
    namespace = _namespace()
    strategy = _strategy(namespace, tmp_path, lora_int_ids=[7, 8])

    with pytest.raises(AdapterInitError) as caught:
        asyncio.run(strategy._admit_lora_request())

    message = str(caught.value)
    assert "must see exactly one adapter" in message
    assert "2 adapters" in message
    assert "[7, 8]" in message
    assert namespace["writes"].calls == []
    assert read_init_receipt(tmp_path / "init_receipt.json")["vllm_admission"] is None


def test_extra_adapter_refuses_even_without_a_declared_adapter(tmp_path):
    # An engine assembled for one adapter that suddenly holds two is a
    # misassembly regardless of what the config claims.
    namespace = _namespace()
    strategy = _strategy(namespace, tmp_path, adapter_path=None, lora_int_ids=[5, 6])

    with pytest.raises(AdapterInitError) as caught:
        asyncio.run(strategy._admit_lora_request())

    assert "must see exactly one adapter" in str(caught.value)


# --- admission record ------------------------------------------------------


def test_present_adapter_records_admission_into_the_existing_receipt(tmp_path):
    _write_receipt(tmp_path)
    namespace = _namespace()
    strategy = _strategy(namespace, tmp_path, lora_int_ids=[7])

    request = asyncio.run(strategy._admit_lora_request())

    assert request.lora_int_id == 7 and isinstance(request, _LoRARequest)
    stored = read_init_receipt(tmp_path / "init_receipt.json")
    assert stored["vllm_admission"] == {"adapter_name": "7", "tensor_count": 336}
    # The rest of the receipt is carried through untouched.
    assert stored["adapter_path"] == str(tmp_path / "pkg" / "default")
    assert stored["layout_manifest_sha256"] == "a" * 64
    assert [record["rank"] for record in stored["rank_records"]] == [0, 1]
    assert stored["optimizer_masters"] is None
    assert len(namespace["writes"].calls) == 1


def test_admission_is_written_only_once_across_generations(tmp_path):
    _write_receipt(tmp_path)
    namespace = _namespace()
    strategy = _strategy(namespace, tmp_path, lora_int_ids=[7])

    asyncio.run(strategy._admit_lora_request())
    first = read_init_receipt(tmp_path / "init_receipt.json")
    asyncio.run(strategy._admit_lora_request())
    second = read_init_receipt(tmp_path / "init_receipt.json")

    assert first == second
    assert len(namespace["writes"].calls) == 1
    assert strategy.model.list_calls == 2


def test_receipt_already_recording_an_admission_is_not_rewritten(tmp_path):
    # The load step may have got there first; a second opinion is not an update.
    _write_receipt(tmp_path, vllm_admission={"adapter_name": "7", "tensor_count": 336})
    namespace = _namespace()
    strategy = _strategy(namespace, tmp_path, lora_int_ids=[9])

    request = asyncio.run(strategy._admit_lora_request())

    assert request.lora_int_id == 9
    assert read_init_receipt(tmp_path / "init_receipt.json")["vllm_admission"] == {
        "adapter_name": "7",
        "tensor_count": 336,
    }
    assert namespace["writes"].calls == []


def test_non_primary_inference_worker_leaves_the_receipt_to_rank_zero(tmp_path):
    _write_receipt(tmp_path)
    namespace = _namespace()
    strategy = _strategy(namespace, tmp_path, lora_int_ids=[7], rank=3)

    asyncio.run(strategy._admit_lora_request())

    assert read_init_receipt(tmp_path / "init_receipt.json")["vllm_admission"] is None


def test_tensor_count_comes_from_the_load_records(tmp_path):
    _write_receipt(tmp_path, rank_records=[{"rank": 0, "keys_loaded": 12, "state_digest": "b" * 64}])
    namespace = _namespace()
    assert namespace["_adapter_tensor_count"](None) == 0
    assert namespace["_adapter_tensor_count"]([]) == 0
    strategy = _strategy(namespace, tmp_path, lora_int_ids=[11])
    asyncio.run(strategy._admit_lora_request())
    assert read_init_receipt(tmp_path / "init_receipt.json")["vllm_admission"]["tensor_count"] == 12


def test_admission_takes_and_releases_a_sibling_lock(tmp_path):
    # The lock file is created next to the receipt and left unlocked when done,
    # so a second rank-0 worker can take it immediately.
    _write_receipt(tmp_path)
    namespace = _namespace()
    strategy = _strategy(namespace, tmp_path, lora_int_ids=[7])

    asyncio.run(strategy._admit_lora_request())

    lock_path = tmp_path / "init_receipt.json.lock"
    assert lock_path.exists()
    with open(lock_path, "a+") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def test_lock_is_released_even_when_the_receipt_is_unreadable(tmp_path):
    (tmp_path / "init_receipt.json").write_text(json.dumps({"schema": "wrong"}))
    namespace = _namespace()
    strategy = _strategy(namespace, tmp_path, lora_int_ids=[7])

    with pytest.raises(AdapterInitError):
        asyncio.run(strategy._admit_lora_request())

    with open(tmp_path / "init_receipt.json.lock", "a+") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


# --- beam search -----------------------------------------------------------


def test_beam_search_refuses_a_run_that_requires_an_adapter(tmp_path):
    # vLLM's beam_search takes no LoRA request, so this path can only ever use
    # the base weights; for an adapter run that is a silent fallback too.
    namespace = _namespace()
    strategy = _strategy(namespace, tmp_path)

    with pytest.raises(AdapterInitError) as caught:
        asyncio.run(strategy._generate_with_beam_search(batch=None, generation_config={"num_beams": 3}))

    assert "beam search cannot take a LoRA request" in str(caught.value)
    assert "/pkg/default" in str(caught.value)


def test_beam_search_guard_does_not_fire_without_a_declared_adapter(tmp_path):
    namespace = _namespace()
    strategy = _strategy(namespace, tmp_path, adapter_path=None)
    assert strategy._requires_adapter() is False


# --- run without a required adapter ---------------------------------------

def test_no_declared_adapter_keeps_the_old_base_model_behavior(tmp_path):
    _write_receipt(tmp_path)
    before = (tmp_path / "init_receipt.json").read_bytes()
    namespace = _namespace()
    strategy = _strategy(namespace, tmp_path, adapter_path=None, lora_int_ids=[])

    assert asyncio.run(strategy._admit_lora_request()) is None

    assert (tmp_path / "init_receipt.json").read_bytes() == before
    assert namespace["writes"].calls == []
    assert namespace["logger"].warnings == []


def test_lora_engine_without_a_declared_adapter_still_uses_a_present_adapter(tmp_path):
    _write_receipt(tmp_path)
    namespace = _namespace()
    strategy = _strategy(namespace, tmp_path, adapter_path=None, lora_int_ids=[5])

    request = asyncio.run(strategy._admit_lora_request())

    assert request.lora_int_id == 5


# --- missing receipt -------------------------------------------------------


def test_missing_receipt_warns_and_creates_nothing(tmp_path):
    namespace = _namespace()
    strategy = _strategy(namespace, tmp_path, lora_int_ids=[7])

    request = asyncio.run(strategy._admit_lora_request())

    assert request.lora_int_id == 7
    assert not (tmp_path / "init_receipt.json").exists()
    assert len(namespace["logger"].warnings) == 1
    assert "does not exist" in namespace["logger"].warnings[0]
    assert namespace["writes"].calls == []


def test_receipt_path_falls_back_to_the_output_dir(tmp_path):
    namespace = _namespace()
    strategy = _strategy(namespace, tmp_path, receipt=None,
                         model_args_fields=("adapter_name_or_path",))
    assert strategy._init_receipt_path() == str(tmp_path / "init_receipt.json")

    configured = _strategy(namespace, tmp_path, receipt=str(tmp_path / "elsewhere.json"))
    assert configured._init_receipt_path() == str(tmp_path / "elsewhere.json")


def test_unreadable_receipt_is_an_init_failure(tmp_path):
    (tmp_path / "init_receipt.json").write_text(json.dumps({"schema": "wrong"}))
    namespace = _namespace()
    strategy = _strategy(namespace, tmp_path, lora_int_ids=[7])

    with pytest.raises(AdapterInitError) as caught:
        asyncio.run(strategy._admit_lora_request())

    assert "cannot record vLLM adapter admission" in str(caught.value)
    assert str(tmp_path / "init_receipt.json") in str(caught.value)
