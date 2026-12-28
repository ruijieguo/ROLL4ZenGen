import torch

from .platform import Platform
from .cuda import CudaPlatform
from .npu import NpuPlatform
from .rocm import RocmPlatform
from .unknown import UnknownPlatform
from .cpu import CpuPlatform

from ..utils.logging import get_logger


logger = get_logger()


def _init_platform() -> Platform:
    """
    Detect and initialize the appropriate platform based on available devices.

    Priority:
    1. NPU (torch_npu present and reporting devices)
    2. CUDA (NVIDIA / AMD ROCm)
    3. CPU (fallback)

    Ascend must be checked first: torch_npu's `transfer_to_npu` makes
    `torch.cuda.is_available()` true and reports the NPU as an unrecognized
    "CUDA" device, which used to fall through to UnknownPlatform (ray_device_key
    "GPU"), hiding the node's NPU resources from Ray.

    Returns:
        An instance of a subclass of Platform corresponding to the detected hardware.
    """
    try:
        import torch_npu  # noqa: F401

        if torch.npu.is_available():
            logger.debug("Detected torch_npu device. Initializing NPU platform.")
            return NpuPlatform()
    except (ImportError, AttributeError, RuntimeError):
        pass

    if torch.cuda.is_available():
        device_name = torch.cuda.get_device_name().upper()
        logger.debug(f"Detected CUDA device: {device_name}")
        if "NVIDIA" in device_name:
            logger.debug("Initializing CUDA platform (NVIDIA).")
            return CudaPlatform()
        elif "AMD" in device_name:
            logger.debug("Initializing ROCm platform (AMD).")
            return RocmPlatform()
        logger.warning("Unrecognized CUDA device. Falling back to UnknownPlatform.")
        return UnknownPlatform()

    logger.debug("No supported accelerator detected. Initializing CPU platform.")
    return CpuPlatform()


# Global singleton representing the current platform in use.
current_platform: Platform = _init_platform()


def get_gpu_type() -> str:
    """Return a normalized accelerator model name, e.g. "H20", "MI308X", "910B".

    Returns "" when no accelerator is available or detection fails.
    """
    try:
        device_module = getattr(torch, current_platform.device_type, None)
        if device_module is None or not device_module.is_available():
            return ""
        name = device_module.get_device_name(0)
        name = name.upper().replace(" ", "-")
        for prefix in ("NVIDIA-", "AMD-"):
            if name.startswith(prefix):
                name = name[len(prefix):]
        return name
    except Exception as e:
        logger.warning(f"Failed to detect gpu type: {e}")
        return ""


__all__ = [
    "Platform",
    "current_platform",
    "get_gpu_type",
]
