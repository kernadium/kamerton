//! One HIP compiler-input authentication per engine process, shared by the capability query and
//! every engine construction.

/// This process's one HIP compiler-input authentication, shared by the capability query and
/// every engine construction; a new engine process authenticates again.
#[cfg(feature = "hip")]
static PROCESS_HIP_COMPILATION_INPUTS: kamerton_native_inputs::ProcessHipCompilationInputs =
    kamerton_native_inputs::ProcessHipCompilationInputs::new();

pub(super) fn hip_compilation_inputs(
    device: &cubecl::Device,
) -> Result<Option<kamerton_native_inputs::HipCompilationInputs>, String> {
    kamerton_native_inputs::authenticate_native_configuration_inputs()?;
    #[cfg(feature = "hip")]
    if matches!(device, cubecl::Device::Hip(_)) {
        cubecl_hip_sys::runtime_version()?;
        return PROCESS_HIP_COMPILATION_INPUTS
            .authenticate(&cubecl_hip_sys::loaded_library_paths()?)
            .map(Some);
    }
    let _device = device;
    Ok(None)
}
