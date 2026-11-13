"""The partial-view switch must relax only shard-access validation, nothing else."""

import os

import pytest

pytest.importorskip("megatron")
checkpointing = pytest.importorskip("mcore_adapter.checkpointing")


class _FakeModels:
    def sharded_state_dict(self):
        return {}


def _run(monkeypatch, value):
    captured = {}

    def fake_load(sharded_state_dict, checkpoint_dir, **kwargs):
        captured["args"] = (sharded_state_dict, checkpoint_dir)
        captured["kwargs"] = kwargs
        return {}

    monkeypatch.setattr(checkpointing.dist_checkpointing, "load", fake_load)
    if value is None:
        monkeypatch.delenv("ROLL_DIST_CKPT_PARTIAL_VIEW", raising=False)
    else:
        monkeypatch.setenv("ROLL_DIST_CKPT_PARTIAL_VIEW", value)
    return captured, checkpointing._load_dist_checkpoint("/ckpt/iter_0000001/dist_model", _FakeModels())


def test_default_keeps_shard_validation(monkeypatch):
    captured, _ = _run(monkeypatch, None)
    assert captured["args"][1] == "/ckpt/iter_0000001/dist_model"
    assert captured["kwargs"]["validate_access_integrity"] is True


def test_partial_view_disables_shard_validation(monkeypatch):
    captured, _ = _run(monkeypatch, "1")
    assert captured["kwargs"]["validate_access_integrity"] is False


def test_flag_with_any_other_value_keeps_validation(monkeypatch):
    captured, _ = _run(monkeypatch, "0")
    assert captured["kwargs"]["validate_access_integrity"] is True
