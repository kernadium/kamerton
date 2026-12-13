//! Backend-free use of the ordinary parameter materializer and canonical state writer.

use kamerton_configuration::{AuthenticatedInitializationInput, ModelConfiguration};
use kamerton_determinism::StrictNormalMath;

use super::CubeClEngineStateError;

pub(crate) fn materialize_initial_parameters(
    model: &ModelConfiguration,
    input: &AuthenticatedInitializationInput,
) -> Result<Vec<u8>, CubeClEngineStateError> {
    let mut math =
        StrictNormalMath::admit().map_err(super::CubeClParameterInitializationError::from)?;
    let parameters = kamerton_host_parameters::materialize_parameter_entries_with_math(
        model,
        input.parameter_seed(),
        &mut math,
    )?;
    let records = kamerton_host_parameters::encode_parameter_entries(&parameters)?;
    Ok(crate::write_tensor_pack(records)?)
}
