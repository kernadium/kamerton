//! Complete rust_cubecl parameter materialization followed by atomic runtime adoption.

use cubecl::prelude::Client;
use kamerton_configuration::ModelConfiguration;
#[cfg(test)]
use kamerton_determinism::NormalMath;
use kamerton_determinism::StrictNormalMath;
use kamerton_host_parameters::{
    materialize_parameter_entries_with_math, validate_normal_math_identity,
};

use super::CubeClParameterInitializationError;
use super::registry::{CubeClParameterRegistry, HostParameter};

pub(super) fn initialize_parameters(
    client: &Client,
    model: &ModelConfiguration,
    parameter_seed: u64,
) -> Result<CubeClParameterRegistry, CubeClParameterInitializationError> {
    let mut normal_math = StrictNormalMath::admit()?;
    validate_normal_math_identity(&normal_math)?;
    let host_parameters =
        materialize_parameter_entries_with_math(model, parameter_seed, &mut normal_math)?;
    upload_parameters(client, host_parameters)
}

#[cfg(test)]
pub(super) fn initialize_parameters_with_math<Math: NormalMath + ?Sized>(
    client: &Client,
    model: &ModelConfiguration,
    parameter_seed: u64,
    normal_math: &mut Math,
) -> Result<CubeClParameterRegistry, CubeClParameterInitializationError> {
    let host_parameters =
        materialize_parameter_entries_with_math(model, parameter_seed, normal_math)?;
    upload_parameters(client, host_parameters)
}

fn upload_parameters(
    client: &Client,
    host_parameters: Vec<HostParameter>,
) -> Result<CubeClParameterRegistry, CubeClParameterInitializationError> {
    let parameters = CubeClParameterRegistry::upload(client, host_parameters)?;
    client
        .flush()
        .map_err(|error| CubeClParameterInitializationError::Runtime {
            detail: error.to_string(),
        })?;
    Ok(parameters)
}
