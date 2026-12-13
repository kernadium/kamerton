//! Isolated runtime-route adapter for the rust_cubecl process runner.
//!
//! Every runner-side `cubecl::hip` and `cubecl::cpu` runtime operation lives in this module; the
//! compile-time offered-route table stays in `execution_resolution`. Capability admission,
//! evidence projection, initialization, and resident verbs remain runtime-generic over
//! [`CubeClRuntimeRoute`].

use crate::engine::{CubeClCapabilityError, CubeClRuntimeRoute};

use super::operation_failure::OperationFailure;

#[cfg(test)]
const CPU_NOT_PROCESS_ROUTE: &str = "CPU is a test-only kernel reference, not a process route";
const HIP_NOT_OFFERED: &str = "this executable does not offer the HIP route";

/// Refuses a runtime absent from this executable before any device work or state adoption.
pub(super) fn require_compiled_route(route: CubeClRuntimeRoute) -> Result<(), OperationFailure> {
    if matches!(route, CubeClRuntimeRoute::HipAccelerator) && !cfg!(feature = "hip") {
        return Err(OperationFailure::unimplemented(HIP_NOT_OFFERED));
    }
    Ok(())
}

/// Opens the device backing `route` for a capability query, or reports it unavailable when
/// uncompiled.
pub(super) fn open_device_for_capability(
    route: CubeClRuntimeRoute,
) -> Result<cubecl::Device, CubeClCapabilityError> {
    match route {
        #[cfg(test)]
        CubeClRuntimeRoute::CpuDiagnostic => Ok(cubecl::Device::Cpu(cubecl::cpu::CpuDevice)),
        CubeClRuntimeRoute::HipAccelerator => {
            open_hip_device().ok_or(CubeClCapabilityError::RuntimeUnavailable {
                runtime_type: "the HIP runtime is not built into this executable",
            })
        }
    }
}

/// Probes the physical device backing `route` for resident capability evidence.
///
/// Returns `Ok(None)` when the runtime is linked without a present device, or an error when the
/// offered route is not compiled into this executable.
pub(super) fn probe_resident_device(
    route: CubeClRuntimeRoute,
) -> Result<Option<cubecl::Device>, OperationFailure> {
    match route {
        #[cfg(test)]
        CubeClRuntimeRoute::CpuDiagnostic => Ok(Some(cubecl::Device::Cpu(cubecl::cpu::CpuDevice))),
        CubeClRuntimeRoute::HipAccelerator => probe_hip_device(),
    }
}

/// Contains a runtime panic inside the ordinary operation's failed-outcome publication.
pub(super) fn contain_runtime_panic<TValue>(
    route: CubeClRuntimeRoute,
    operation_label: &str,
    operation: impl FnOnce() -> Result<TValue, OperationFailure>,
) -> Result<TValue, OperationFailure> {
    catch_runtime_panic(route, operation_label, operation, OperationFailure::failed)
}

/// Opens the resolved route's device and runs `operation` with any runtime panic contained.
pub(super) fn run_on_route<TValue>(
    runtime_route: CubeClRuntimeRoute,
    operation_label: &str,
    operation: impl FnOnce(&cubecl::Device) -> Result<TValue, OperationFailure>,
) -> Result<TValue, OperationFailure> {
    match runtime_route {
        #[cfg(test)]
        CubeClRuntimeRoute::CpuDiagnostic => {
            Err(OperationFailure::unimplemented(CPU_NOT_PROCESS_ROUTE))
        }
        CubeClRuntimeRoute::HipAccelerator => match open_hip_device() {
            Some(device) => {
                contain_runtime_panic(runtime_route, operation_label, || operation(&device))
            }
            None => Err(OperationFailure::unimplemented(HIP_NOT_OFFERED)),
        },
    }
}

/// Runs initialization on the resolved route's device with panic containment, or reports
/// unimplemented / test-only CPU refusal.
pub(super) fn run_initialization<TValue, TError>(
    route: CubeClRuntimeRoute,
    operation: impl FnOnce(&cubecl::Device) -> Result<TValue, TError>,
    on_failed: impl FnOnce(String) -> TError,
    on_unimplemented: impl FnOnce(&'static str) -> TError,
) -> Result<TValue, TError> {
    match route {
        #[cfg(test)]
        CubeClRuntimeRoute::CpuDiagnostic => Err(on_failed(CPU_NOT_PROCESS_ROUTE.to_owned())),
        CubeClRuntimeRoute::HipAccelerator => match open_hip_device() {
            Some(device) => catch_runtime_panic(route, "init", || operation(&device), on_failed),
            None => Err(on_unimplemented(HIP_NOT_OFFERED)),
        },
    }
}

fn catch_runtime_panic<TValue, TError>(
    route: CubeClRuntimeRoute,
    operation_label: &str,
    operation: impl FnOnce() -> Result<TValue, TError>,
    on_panic: impl FnOnce(String) -> TError,
) -> Result<TValue, TError> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(operation))
        .unwrap_or_else(|_| Err(on_panic(panic_message(route, operation_label))))
}

/// Reports the compiler backend resolved for `route` by this executable's pinned CubeCL JIT.
pub(super) fn resolved_compiler(route: CubeClRuntimeRoute) -> &'static str {
    match route {
        #[cfg(test)]
        CubeClRuntimeRoute::CpuDiagnostic => "cubecl_cpu_llvm",
        CubeClRuntimeRoute::HipAccelerator => {
            #[cfg(feature = "hip")]
            match cubecl::hip::compiler::HipBackend::default() {
                cubecl::hip::compiler::HipBackend::Cpp => "hip_cpp",
                cubecl::hip::compiler::HipBackend::Llvm => "hip_llvm_amdgpu",
            }
            #[cfg(not(feature = "hip"))]
            "hip_compiler_not_compiled"
        }
    }
}

fn panic_message(route: CubeClRuntimeRoute, operation_label: &str) -> String {
    format!(
        "the {} runtime panicked before {operation_label} completed",
        route.runtime_label()
    )
}

fn open_hip_device() -> Option<cubecl::Device> {
    #[cfg(feature = "hip")]
    {
        Some(cubecl::Device::Hip(cubecl::hip::AmdDevice::default()))
    }
    #[cfg(not(feature = "hip"))]
    {
        None
    }
}

fn probe_hip_device() -> Result<Option<cubecl::Device>, OperationFailure> {
    #[cfg(feature = "hip")]
    {
        use cubecl::device::DeviceUnavailable;
        match cubecl::Device::rocm(0) {
            Ok(device) => Ok(Some(device)),
            Err(DeviceUnavailable::NotLinked(_) | DeviceUnavailable::NoSuchDevice { .. }) => {
                Ok(None)
            }
        }
    }
    #[cfg(not(feature = "hip"))]
    {
        Err(OperationFailure::failed(
            "resident inventory names an uncompiled route",
        ))
    }
}
