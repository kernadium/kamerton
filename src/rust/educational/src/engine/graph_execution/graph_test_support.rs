//! Fixed one-block graph construction shared only by engine behavior tests.

use crate::configuration::{
    AdmittedConfiguration, ConfigurationError, ModelConfiguration, ModelConfigurationValues,
    ParameterKind, ParameterShapePlan, configuration_sha256,
};
use crate::data_type::Tensor;
use crate::kernels::EducationalExecutionProfile;
use kamerton_contracts::v1::TensorShape;

use super::super::{InitializedEngine, ParameterInitializationError, ParameterRegistry};
use super::{super::ParameterRegistryEntry, graph_state::RetainedForwardState};

/// The graph-only configuration shrunk to one block, batch size 3 and every width 2, stored in
/// the profile's dtype, with softmax cross entropy instead of mean squared error on request.
pub(in crate::engine) fn small_graph_configuration(
    profile: EducationalExecutionProfile,
    cross_entropy: bool,
) -> Result<AdmittedConfiguration, Box<dyn std::error::Error>> {
    let mut payload = String::from_utf8(crate::test_support::GRAPH_ONLY.to_vec())?;
    for (before, after) in [
        ("\"batch_size\":4", "\"batch_size\":3"),
        ("\"block_count\":2", "\"block_count\":1"),
        ("\"input_width\":64", "\"input_width\":2"),
        ("\"intermediate_width\":170", "\"intermediate_width\":2"),
        ("\"model_width\":64", "\"model_width\":2"),
        ("\"output_width\":64", "\"output_width\":2"),
    ] {
        payload = payload.replacen(before, after, 1);
    }
    if profile == EducationalExecutionProfile::Binary32Diagnostic {
        payload = payload.replace("\"bf16\"", "\"fp32\"");
    }
    if cross_entropy {
        payload = payload.replace("mean_squared_error", "softmax_cross_entropy");
    }
    Ok(AdmittedConfiguration::admit(
        payload.as_bytes(),
        payload.len() as u64,
        &configuration_sha256(payload.as_bytes()),
    )?)
}

pub(in crate::engine) fn model(
    output_bias: bool,
    output_width: i32,
    rms_epsilon: f64,
) -> Result<ModelConfiguration, ConfigurationError> {
    ModelConfiguration::new(ModelConfigurationValues {
        input_width: 1,
        model_width: 1,
        intermediate_width: 1,
        block_count: 1,
        output_width,
        output_bias,
        rms_epsilon,
    })
}

pub(in crate::engine) fn engine(
    model: ModelConfiguration,
) -> Result<InitializedEngine, ParameterInitializationError> {
    let plan = ParameterShapePlan::new(&model);
    let parameter_count = usize::try_from(plan.parameter_count())
        .map_err(|_| ParameterInitializationError::ExtentUnrepresentable)?;
    let mut entries = Vec::new();
    entries
        .try_reserve_exact(parameter_count)
        .map_err(|_| ParameterInitializationError::AllocationFailed)?;
    for parameter_index in 0..plan.parameter_count() {
        let descriptor = plan.descriptor(parameter_index)?;
        let value = match descriptor.kind() {
            ParameterKind::MatrixWeight => {
                let ordinal = plan.matrix_ordinal(&descriptor)?;
                (ordinal + 1) as f32
            }
            ParameterKind::NormalizationScale => 1.0_f32,
            ParameterKind::Bias => 0.0_f32,
        };
        let value_count = usize::try_from(descriptor.shape().element_count())
            .map_err(|_| ParameterInitializationError::ExtentUnrepresentable)?;
        entries.push(ParameterRegistryEntry::new(
            descriptor,
            vec![value; value_count],
        )?);
    }
    Ok(InitializedEngine {
        parameter_registry: ParameterRegistry::new(entries),
        activation_cache: None,
        model_configuration: model,
        forward_state: None::<RetainedForwardState>,
    })
}

pub(in crate::engine) fn binary32(
    values: &[f32],
    dimensions: &[u64],
) -> Result<Tensor<f32>, Box<dyn std::error::Error>> {
    Ok(Tensor::new(values.to_vec(), TensorShape::new(dimensions)?)?)
}

pub(in crate::engine) fn unsigned32(
    values: &[u32],
    dimensions: &[u64],
) -> Result<Tensor<u32>, Box<dyn std::error::Error>> {
    Ok(Tensor::new(values.to_vec(), TensorShape::new(dimensions)?)?)
}
