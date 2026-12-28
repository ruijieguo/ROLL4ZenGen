# SPDX-License-Identifier: Apache-2.0
"""Ascend NPU host-memory offload for the frozen PLE n-gram table.

On CUDA the fork keeps the table in pinned host memory and reads it from the
device through UVA. Ascend exposes the same primitive through AscendCL:
``aclrtHostRegister(ptr, size, ACL_HOST_REGISTER_MAPPED, &dev_ptr)`` maps
page-locked host memory into the device address space, and
``aclrtHostGetDevicePointer`` returns the device pointer that kernels can read.
The pointer can be wrapped in an NPU tensor with torch_npu's storage/metadata
constructors, so the embedding lookup stays a normal device op (capturable by
ACL graph) while the 12.8 GiB shard lives in host RAM instead of HBM.

Host-mapped memory is read-only from the device: an SDMA copy into it fails
with 507001, so the table is loaded from the CPU host view and only read by
device kernels.
"""

from __future__ import annotations

import ctypes
import os

import torch
from torch import nn

_MAPPED_HOST_ALLOCS: list[tuple[torch.Tensor, int]] = []
_ACL = None


def ple_host_offload_enabled() -> bool:
    """Whether the PLE n-gram table is placed in mapped host memory."""
    return os.environ.get("QWEN38_NPU_PLE_OFFLOAD", "1").lower() not in (
        "0",
        "false",
        "off",
        "no",
    )


def is_offload_process() -> bool:
    """True only inside the CUDA fork's dedicated offload process.

    The NPU path keeps the table in the serving process itself (mapped host
    memory), so there is no separate offload worker.
    """
    return False


def _acl_library():
    global _ACL
    if _ACL is not None:
        return _ACL
    last_error = None
    for name in ("libascendcl.so", "libascendcl.so.1"):
        try:
            lib = ctypes.CDLL(name)
            break
        except OSError as exc:
            last_error = exc
    else:  # pragma: no cover - NPU runtime always provides libascendcl
        raise RuntimeError("libascendcl.so is not available") from last_error

    lib.aclrtHostRegister.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.aclrtHostRegister.restype = ctypes.c_int
    lib.aclrtHostGetDevicePointer.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_uint32,
    ]
    lib.aclrtHostGetDevicePointer.restype = ctypes.c_int
    lib.aclrtHostUnregister.argtypes = [ctypes.c_void_p]
    lib.aclrtHostUnregister.restype = ctypes.c_int
    _ACL = lib
    return lib


def map_pinned_host_tensor(host: torch.Tensor) -> torch.Tensor:
    """Return an NPU tensor view of a contiguous page-locked CPU tensor."""
    if host.device.type != "cpu":
        raise ValueError("host tensor must be on CPU")
    if not host.is_contiguous():
        raise ValueError("host tensor must be contiguous")
    if not host.is_pinned():
        raise ValueError("host tensor must be page-locked (pin_memory=True)")
    import torch_npu  # noqa: F401 - registers the npu device backend

    device_index = torch.npu.current_device()
    device = torch.device(f"npu:{device_index}")
    host_ptr = host.data_ptr()
    nbytes = host.numel() * host.element_size()
    acl = _acl_library()
    mapped = ctypes.c_void_p()
    rc = acl.aclrtHostRegister(
        ctypes.c_void_p(host_ptr), nbytes, 0, ctypes.byref(mapped)
    )
    if rc != 0:
        raise RuntimeError(f"aclrtHostRegister failed with rc={rc}")
    device_ptr = ctypes.c_void_p()
    rc = acl.aclrtHostGetDevicePointer(
        ctypes.c_void_p(host_ptr), ctypes.byref(device_ptr), 0
    )
    if rc != 0 or not device_ptr.value:
        raise RuntimeError(
            f"aclrtHostGetDevicePointer failed with rc={rc}"
        )
    dev_ptr = int(device_ptr.value)
    storage = torch_npu._C._construct_storage_from_data_pointer(
        dev_ptr, device, host.untyped_storage().nbytes()
    )
    metadata = {
        "size": tuple(host.shape),
        "stride": tuple(host.stride()),
        "nbytes": host.untyped_storage().nbytes(),
        "dtype": host.dtype,
        "data_ptr": dev_ptr,
        "storage_offset": host.storage_offset(),
        "device": device,
        "npu_format": 2,  # ACL_FORMAT_ND
        "layout": torch.strided,
        "requires_grad": False,
    }
    view = torch_npu._C._construct_NPU_Tensor_From_Storage_And_Metadata(
        metadata, storage
    )
    if tuple(view.shape) != tuple(host.shape) or view.dtype != host.dtype:
        raise RuntimeError("mapped NPU view does not match host tensor")
    _MAPPED_HOST_ALLOCS.append((host, host_ptr))
    return view


def allocate_mapped_host_tensor(
    shape: tuple[int, ...], dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    """Allocate page-locked host storage and return (host_view, npu_view)."""
    host = torch.empty(tuple(shape), dtype=dtype, device="cpu", pin_memory=True)
    try:
        view = map_pinned_host_tensor(host)
    except Exception:
        del host
        raise
    return host, view


_HOST_OFFLOAD_METHOD_CLS = None


def build_host_offload_embedding_method():
    """QuantizeMethodBase that keeps the embedding weight in mapped host RAM."""
    global _HOST_OFFLOAD_METHOD_CLS
    if _HOST_OFFLOAD_METHOD_CLS is None:
        from vllm.model_executor.layers.vocab_parallel_embedding import (
            UnquantizedEmbeddingMethod,
        )
        from vllm.model_executor.utils import set_weight_attrs

        class _HostOffloadUnquantizedEmbeddingMethod(UnquantizedEmbeddingMethod):
            requires_device_loading = False

            def create_weights(
                self,
                layer: torch.nn.Module,
                input_size_per_partition: int,
                output_partition_sizes: list[int],
                input_size: int,
                output_size: int,
                params_dtype: torch.dtype,
                **extra_weight_attrs,
            ):
                del input_size, output_size
                rows = sum(output_partition_sizes)
                host, view = allocate_mapped_host_tensor(
                    (rows, input_size_per_partition), params_dtype
                )
                print(
                    "[ple-offload] ngram table mapped host memory: "
                    f"rows={rows} dim={input_size_per_partition} "
                    f"dtype={params_dtype} host_ptr={hex(host.data_ptr())} "
                    f"device_ptr={hex(view.data_ptr())}",
                    flush=True,
                )
                weight = nn.Parameter(view, requires_grad=False)
                set_weight_attrs(weight, {"input_dim": 1, "output_dim": 0})
                layer.register_parameter("weight", weight)
                set_weight_attrs(weight, extra_weight_attrs)
                layer._ple_host_weight = host
                layer._ple_mapped_weight = view

        _HOST_OFFLOAD_METHOD_CLS = _HostOffloadUnquantizedEmbeddingMethod
    return _HOST_OFFLOAD_METHOD_CLS()


class _HostOffloadQuantConfig:
    """Minimal QuantizationConfig spelling for the PLE embedding layer.

    AscendVocabParallelEmbedding accepts `quant_config` (not `quant_method`)
    and resolves the method through `quant_config.get_quant_method`.
    """

    online_quantization_config = None
    packed_modules_mapping: dict[str, object] = {}

    def __init__(self, method) -> None:
        self._method = method

    def get_quant_method(self, layer, prefix: str = ""):
        del layer, prefix
        return self._method


def build_host_offload_quant_config() -> _HostOffloadQuantConfig:
    return _HostOffloadQuantConfig(build_host_offload_embedding_method())


class PleOffloadLayer(nn.Module):
    """Base class for PLE embedding layers; table storage is backend-specific."""

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        query_start_loc: torch.Tensor,
        ngram_context: torch.Tensor,
        output_buffer: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.forward_impl(
            hidden_states, input_ids, query_start_loc, ngram_context, output_buffer
        )

    @staticmethod
    def get_target_device() -> torch.device:
        if hasattr(torch, "npu") and torch.npu.is_available():
            return torch.device(f"npu:{torch.npu.current_device()}")
        return torch.device("cpu")


__all__ = [
    "PleOffloadLayer",
    "allocate_mapped_host_tensor",
    "build_host_offload_embedding_method",
    "is_offload_process",
    "map_pinned_host_tensor",
    "ple_host_offload_enabled",
]
