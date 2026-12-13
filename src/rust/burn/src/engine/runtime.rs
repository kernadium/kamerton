//! Explicit runtime selection for the single shared Burn model.
/// Initializes one unregistered rust_burn model on Burn's selected ROCm autodiff route.
///
/// With the crate's default features the underlying route is
/// `Autodiff<Fusion<CubeBackend>>`. Disabling the `fusion` feature retains a distinct
/// source-identical comparison arm. This constructor makes no engine registration, numerical
/// conformance, optimizer, whole-graph, or artifact-publication claim. Its numeric device selector
/// is local candidate configuration and does not assign meaning to an unregistered execution
/// identity.
///
/// # Errors
///
/// Returns a typed plan, allocation, PRNG, strict-math, or finite-value refusal before publishing
/// an owner.
#[cfg(feature = "rocm")]
pub fn initialize_rocm_unregistered(
    configuration: &AdmittedConfiguration,
    initialization_input: &AuthenticatedInitializationInput,
    device_index: usize,
) -> Result<InitializedBurnEngine, BurnParameterInitializationError> {
    hip_compilation_inputs()
        .map_err(|detail| BurnParameterInitializationError::RuntimeCompilationInputs { detail })?;
    let device = crate::graph_support::rocm_autodiff_device(device_index);
    super::initialize_on_device(
        configuration,
        initialization_input.parameter_seed(),
        &device,
        BurnRuntimeRoute::Rocm,
    )
}

use burn::tensor::Device;
use kamerton_configuration::{AdmittedConfiguration, AuthenticatedInitializationInput};

use super::{BurnParameterInitializationError, BurnRuntimeRoute, InitializedBurnEngine};

pub(super) fn select(
    configuration: &AdmittedConfiguration,
) -> Result<(Device, BurnRuntimeRoute), BurnParameterInitializationError> {
    kamerton_native_inputs::authenticate_native_configuration_inputs()
        .map_err(|detail| BurnParameterInitializationError::RuntimeCompilationInputs { detail })?;
    match configuration.execution_configuration().backend_id() {
        #[cfg(feature = "cpu")]
        "burn_flex" => Ok((
            crate::graph_support::cpu_autodiff_device(),
            BurnRuntimeRoute::HostFlex,
        )),
        #[cfg(feature = "rocm")]
        "burn_rocm" => {
            hip_compilation_inputs().map_err(|detail| {
                BurnParameterInitializationError::RuntimeCompilationInputs { detail }
            })?;
            Ok((
                crate::graph_support::rocm_autodiff_device(0),
                BurnRuntimeRoute::Rocm,
            ))
        }
        _ => Err(BurnParameterInitializationError::UnsupportedRuntimeRoute),
    }
}

/// This process's one HIP compiler-input authentication, shared by the capability query and
/// every engine construction; a new engine process authenticates again.
#[cfg(feature = "rocm")]
static PROCESS_HIP_COMPILATION_INPUTS: kamerton_native_inputs::ProcessHipCompilationInputs =
    kamerton_native_inputs::ProcessHipCompilationInputs::new();

#[cfg(feature = "rocm")]
pub(super) fn hip_compilation_inputs()
-> Result<kamerton_native_inputs::HipCompilationInputs, String> {
    cubecl_hip_sys::runtime_version()?;
    PROCESS_HIP_COMPILATION_INPUTS.authenticate(&cubecl_hip_sys::loaded_library_paths()?)
}

/// Initializes the explicitly configured compiled backend, without a fallback.
///
/// # Errors
/// Refuses an unavailable selection or an incomplete parameter generation.
pub fn initialize_selected_unregistered(
    configuration: &AdmittedConfiguration,
    input: &AuthenticatedInitializationInput,
) -> Result<InitializedBurnEngine, BurnParameterInitializationError> {
    let (device, route) = select(configuration)?;
    super::initialize_on_device(configuration, input.parameter_seed(), &device, route)
}

/// Initializes the shared model on Burn's own Flex CPU backend.
///
/// # Errors
/// Refuses when CPU support is absent or parameter initialization fails.
pub fn initialize_cpu_unregistered(
    configuration: &AdmittedConfiguration,
    input: &AuthenticatedInitializationInput,
) -> Result<InitializedBurnEngine, BurnParameterInitializationError> {
    #[cfg(feature = "cpu")]
    {
        kamerton_native_inputs::authenticate_native_configuration_inputs().map_err(|detail| {
            BurnParameterInitializationError::RuntimeCompilationInputs { detail }
        })?;
        let device = crate::graph_support::cpu_autodiff_device();
        super::initialize_on_device(
            configuration,
            input.parameter_seed(),
            &device,
            BurnRuntimeRoute::HostFlex,
        )
    }
    #[cfg(not(feature = "cpu"))]
    {
        let _ = (configuration, input);
        Err(BurnParameterInitializationError::UnsupportedRuntimeRoute)
    }
}
