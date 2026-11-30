"""Tests for recovering ``AdapterInitError`` from a ``ray.get`` boundary.

The walker is pure, so the wrappers here mimic Ray's two shapes: a live
exception on ``__cause__`` (``RayTaskError`` raised over a local worker
exception) and a ``RayTaskError`` that can only rebuild a typed instance through
``as_instanceof_cause``. The driver-side parser and ``model_args`` writes are
tested through ``run_sft_validation`` imported by path, which works without GPU
packages because both live above ``main``'s heavy imports.
"""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

from roll.utils.adapter_init import INIT_EXIT, AdapterInitError
from roll.utils.adapter_init_errors import (
    find_adapter_init_error,
    raise_unwrapped_adapter_init_error,
)


_RUNNER_PATH = Path(__file__).parents[3] / "scripts/qwen38/run_sft_validation.py"
_SPEC = importlib.util.spec_from_file_location("qwen38_sft_validation_init_args", _RUNNER_PATH)
_RUNNER = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_RUNNER)


class RayTaskErrorLike(Exception):
    """Stand-in for ``ray.exceptions.RayTaskError`` with a plain ``cause``."""

    def __init__(self, cause):
        super().__init__(f"{type(cause).__name__}: {cause}")
        self.cause = cause


class TypedOnlyRayTaskError(Exception):
    """A ``RayTaskError`` whose exception is only reachable through its converter."""

    def __init__(self, inner):
        super().__init__(f"{type(inner).__name__}: {inner}")
        self._inner = inner

    def as_instanceof_cause(self):
        return self._inner


def test_direct_adapter_init_error_is_returned_as_is():
    error = AdapterInitError("layout mismatch at parallel.tensor_parallel_size")
    assert find_adapter_init_error(error) is error


def test_error_wrapped_once_is_found():
    error = AdapterInitError("missing adapter_layout.json")
    assert find_adapter_init_error(RayTaskErrorLike(error)) is error


def test_error_wrapped_twice_is_found():
    error = AdapterInitError("rank 3: digest mismatch")
    wrapped = RayTaskErrorLike(RayTaskErrorLike(error))
    assert find_adapter_init_error(wrapped) is error


def test_error_reachable_only_through_cause_dunder_is_found():
    error = AdapterInitError("optimizer master parameters not found")
    try:
        raise RayTaskErrorLike("outer") from error
    except RayTaskErrorLike as wrapped:
        assert find_adapter_init_error(wrapped) is error


def test_error_reachable_only_through_as_instanceof_cause_is_found():
    error = AdapterInitError("no adapter is registered in vLLM")
    assert find_adapter_init_error(TypedOnlyRayTaskError(error)) is error


def test_chain_without_adapter_init_error_returns_none():
    assert find_adapter_init_error(RayTaskErrorLike(ValueError("boom"))) is None
    assert find_adapter_init_error(RuntimeError("plain")) is None


def test_cycles_terminate():
    first = RayTaskErrorLike("a")
    second = RayTaskErrorLike(first)
    first.cause = second
    assert find_adapter_init_error(first) is None


def test_raise_unwrapped_raises_plain_error_and_keeps_message():
    error = AdapterInitError("rank 1: keys_loaded 0, expected 12")
    with pytest.raises(AdapterInitError) as caught:
        raise_unwrapped_adapter_init_error(RayTaskErrorLike(RayTaskErrorLike(error)))
    assert str(caught.value) == "rank 1: keys_loaded 0, expected 12"
    assert isinstance(caught.value.__cause__, RayTaskErrorLike)


def test_raise_unwrapped_reraises_unrelated_error_unchanged():
    original = RayTaskErrorLike(ValueError("oom"))
    with pytest.raises(RayTaskErrorLike) as caught:
        raise_unwrapped_adapter_init_error(original)
    assert caught.value is original


def test_raise_unwrapped_passes_direct_error_through_by_identity():
    error = AdapterInitError("already plain")
    with pytest.raises(AdapterInitError) as caught:
        raise_unwrapped_adapter_init_error(error)
    assert caught.value is error


def test_init_exit_value_is_shared_with_the_driver():
    # The driver imports INIT_EXIT from roll.utils.adapter_init inside main;
    # pinning the value here catches anyone redefining it as a local constant.
    source = _RUNNER_PATH.read_text()
    assert "from roll.utils.adapter_init import INIT_EXIT, AdapterInitError" in source
    assert INIT_EXIT == 65


def _parse(extra):
    return _RUNNER.build_parser().parse_args(
        ["--output-dir", "/tmp/out", "--train-data", "/tmp/train.jsonl",
         "--heldout-data", "/tmp/heldout.jsonl", *extra])


def test_parser_rejects_resume_with_init_adapter():
    with pytest.raises(SystemExit) as caught:
        _parse(["--resume", "/tmp/ckpt", "--init-adapter", "/tmp/adapter"])
    assert caught.value.code == 2


def test_parser_accepts_each_start_mode_alone():
    assert _parse(["--resume", "/tmp/ckpt"]).init_adapter is None
    assert _parse(["--init-adapter", "/tmp/adapter"]).resume is None


def test_help_documents_exit_65():
    # argparse wraps the epilog at the terminal width, so compare on normalized whitespace.
    help_text = " ".join(_RUNNER.build_parser().format_help().split())
    assert "Exit status 65 means adapter initialization from an existing checkpoint failed." in help_text


def test_apply_init_arguments_writes_model_args(tmp_path):
    cfg = SimpleNamespace(sft_train=SimpleNamespace(model_args=SimpleNamespace()))
    args = _parse(["--init-adapter", str(tmp_path / "pkg" / "default"),
                   "--base-weights-digest", "d" * 64])
    _RUNNER.apply_init_arguments(cfg, args, tmp_path)
    model_args = cfg.sft_train.model_args
    assert model_args.adapter_name_or_path == str((tmp_path / "pkg" / "default").resolve())
    assert model_args.init_receipt_path == str((tmp_path / "init_receipt.json").resolve())
    assert model_args.base_weights_digest == "d" * 64


def test_apply_init_arguments_writes_the_receipt_path_for_an_init_run(tmp_path):
    """An init run writes both the adapter path and where its receipt goes.

    A base run must not gain these keys at all (see the test below): its resolved
    config has to stay byte-identical to what it was before init support existed.
    """
    adapter = tmp_path / "inits" / "abcd1234"
    adapter.mkdir(parents=True)
    cfg = SimpleNamespace(sft_train=SimpleNamespace(model_args=SimpleNamespace()))
    args = _parse(["--init-adapter", str(adapter),
                   "--init-receipt", str(tmp_path / "custom" / "receipt.json")])
    _RUNNER.apply_init_arguments(cfg, args, tmp_path)
    model_args = cfg.sft_train.model_args
    assert model_args.adapter_name_or_path == str(adapter.resolve())
    assert model_args.init_receipt_path == str((tmp_path / "custom" / "receipt.json").resolve())
    assert model_args.base_weights_digest is None


def test_apply_init_arguments_leaves_a_base_run_untouched(tmp_path):
    """Ruling 10: no init flags means no new keys, so a base run's config identity holds."""
    cfg = SimpleNamespace(sft_train=SimpleNamespace(model_args=SimpleNamespace()))
    args = _parse([])
    _RUNNER.apply_init_arguments(cfg, args, tmp_path)
    model_args = cfg.sft_train.model_args
    assert not hasattr(model_args, "init_receipt_path")
    assert not hasattr(model_args, "base_weights_digest")
    assert model_args.adapter_name_or_path is None
