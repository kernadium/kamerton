//! Complete host parameter materialization followed by atomic Burn tensor adoption.

use burn::tensor::Device;
use kamerton_configuration::ModelConfiguration;
use kamerton_determinism::{NormalMath, StrictNormalMath};
use kamerton_host_parameters::{
    materialize_parameter_entries_with_math, validate_normal_math_identity,
};

use super::BurnParameterInitializationError;
use super::registry::BurnParameterRegistry;

pub(super) fn initialize_parameters(
    device: &Device,
    model: &ModelConfiguration,
    parameter_seed: u64,
) -> Result<BurnParameterRegistry, BurnParameterInitializationError> {
    let mut normal_math = StrictNormalMath::admit()?;
    initialize_parameters_with_admitted_math(device, model, parameter_seed, &mut normal_math)
}

pub(super) fn initialize_parameters_with_admitted_math<Math: NormalMath + ?Sized>(
    device: &Device,
    model: &ModelConfiguration,
    parameter_seed: u64,
    normal_math: &mut Math,
) -> Result<BurnParameterRegistry, BurnParameterInitializationError> {
    validate_normal_math_identity(normal_math)?;
    initialize_parameters_with_math(device, model, parameter_seed, normal_math)
}

pub(super) fn initialize_parameters_with_math<Math: NormalMath + ?Sized>(
    device: &Device,
    model: &ModelConfiguration,
    parameter_seed: u64,
    normal_math: &mut Math,
) -> Result<BurnParameterRegistry, BurnParameterInitializationError> {
    let host_parameters =
        materialize_parameter_entries_with_math(model, parameter_seed, normal_math)?;
    BurnParameterRegistry::upload(device, host_parameters)
}
