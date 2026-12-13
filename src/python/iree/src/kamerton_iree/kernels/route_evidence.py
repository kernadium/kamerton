"""Kernel-owned python_iree physical-route record; constructing a value is not observation."""

from dataclasses import dataclass


@dataclass(frozen=True)
class IreeRouteEvidence:
    """Retain executed compiler/artifact/runtime/device facts from the owning runtime.

    A persisted value describes its original producer only. It is not evidence
    that a consumer executed that graph, opened a device, or measured that ISA.
    The runner must authenticate producer/source bindings before importing it.

    A compiler-selected contraction policy makes no universal fused/unfused claim:
    the compiler identity and exact StableHLO/VMFB hashes bind this invocation;
    operand shapes are part of the hashed module. Discriminator words characterize
    only that toolchain/module/shape, not every lowering of the same operation.
    """

    compiler_version: str
    runtime_version: str
    rocm_version: str
    compiler_target_device: str
    target_architecture: str
    hal_driver: str
    hal_device_id: str
    hal_device_name: str
    hal_device_path: str
    hal_devices_enumerated: int
    stablehlo_module_sha256: str
    vmfb_sha256: str
    numeric_route: str
    reduction_route: str
    contraction_policy: str
    nonfinite_status_route: str
    input_transfer_route: str
    layout_materialization_count: int
