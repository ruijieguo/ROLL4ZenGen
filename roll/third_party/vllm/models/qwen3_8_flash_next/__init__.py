# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen3.8-Flash-Next model package."""

from typing import TYPE_CHECKING, Any

from .common.hyperconnection import (
    GatedResidual,
    GroupedGemmaRMSNorm,
    HyperConnectionBase,
    HyperConnectionConfig,
)


def _ensure_config_module_alias() -> None:
    """Expose this package's config classes under vLLM's config namespace.

    The CUDA build shipped `vllm/transformers_utils/configs/qwen3_8_flash_next.py`
    as a real file, so every backend imports from that dotted path. Upstream
    vllm-ascend does not have it, so the NPU backend registers this package's
    `config` module under the same name instead of forking the vLLM tree.
    """
    import importlib
    import sys

    alias = "vllm.transformers_utils.configs.qwen3_8_flash_next"
    if alias in sys.modules:
        return
    try:
        importlib.import_module(alias)
    except ModuleNotFoundError:
        from . import config as package_config

        sys.modules[alias] = package_config


_ensure_config_module_alias()

if TYPE_CHECKING:
    from .nvidia.model import (
        Qwen3_8FlashNextForCausalLM,
        Qwen3_8FlashNextForConditionalGeneration,
    )
    from .nvidia.mtp import Qwen3_8FlashNextMTP


def _is_npu_platform() -> bool:
    """True when vLLM runs on Ascend NPU (vllm-ascend swaps in its platform)."""
    from vllm.platforms import current_platform

    checker = getattr(current_platform, "is_npu", None)
    if callable(checker):
        try:
            return bool(checker())
        except Exception:  # noqa: BLE001 - platform probes are advisory
            return False
    return getattr(current_platform, "device_type", "") == "npu"


def __getattr__(name: str) -> Any:
    if name in {
        "Qwen3_8FlashNextForCausalLM",
        "Qwen3_8FlashNextForConditionalGeneration",
        "Qwen3_8FlashNextMTP",
    }:
        from vllm.platforms import current_platform

        if current_platform.is_xpu() or current_platform.is_tpu():
            raise NotImplementedError(
                "Qwen3.8-Flash-Next supports CUDA, ROCm and Ascend NPU"
            )
        if _is_npu_platform():
            from .npu.model import (
                Qwen3_8FlashNextForCausalLM,
                Qwen3_8FlashNextForConditionalGeneration,
            )
            from .npu.mtp import Qwen3_8FlashNextMTP
        elif current_platform.is_rocm():
            from .amd.model import (
                Qwen3_8FlashNextForCausalLM,
                Qwen3_8FlashNextForConditionalGeneration,
            )
            from .amd.mtp import Qwen3_8FlashNextMTP
        else:
            from .nvidia.model import (
                Qwen3_8FlashNextForCausalLM,
                Qwen3_8FlashNextForConditionalGeneration,
            )
            from .nvidia.mtp import Qwen3_8FlashNextMTP

        return {
            "Qwen3_8FlashNextForCausalLM": Qwen3_8FlashNextForCausalLM,
            "Qwen3_8FlashNextForConditionalGeneration": (
                Qwen3_8FlashNextForConditionalGeneration
            ),
            "Qwen3_8FlashNextMTP": Qwen3_8FlashNextMTP,
        }[name]
    raise AttributeError(name)


__all__ = [
    "GatedResidual",
    "GroupedGemmaRMSNorm",
    "HyperConnectionBase",
    "HyperConnectionConfig",
    "Qwen3_8FlashNextForCausalLM",
    "Qwen3_8FlashNextForConditionalGeneration",
    "Qwen3_8FlashNextMTP",
]
