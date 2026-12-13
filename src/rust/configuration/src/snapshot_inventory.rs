//! Exact configuration-owned parameter inventory projection.
use crate::{
    ConfigurationError, GraphParameterRole, ModelConfiguration, ParameterKind, ParameterShapePlan,
};
use kamerton_contracts::v1::{
    ProtocolJsonValue,
    snapshot_json::{array, object, string},
};
/// Projects every parameter descriptor in canonical model order.
///
/// # Errors
/// Propagates an invalid parameter-shape descriptor.
pub fn parameter_snapshot_inventory(
    model: &ModelConfiguration,
) -> Result<ProtocolJsonValue, ConfigurationError> {
    let plan = ParameterShapePlan::new(model);
    let mut rows = Vec::new();
    for ordinal in 0..plan.parameter_count() {
        let descriptor = plan.descriptor(ordinal)?;
        let kind = match descriptor.kind() {
            ParameterKind::MatrixWeight => "matrix_weight",
            ParameterKind::NormalizationScale => "normalization_scale",
            ParameterKind::Bias => "bias",
        };
        rows.push(object(vec![
            ("name", string(descriptor.canonical_name())),
            (
                "shape",
                array(descriptor.shape().dimensions().iter().map(string)),
            ),
            ("kind", string(kind)),
            ("graph_role", string(role(descriptor.graph_role()))),
            (
                "block_ordinal",
                descriptor
                    .block_ordinal()
                    .map(string)
                    .unwrap_or(ProtocolJsonValue::Null),
            ),
        ]));
    }
    Ok(array(rows))
}

fn role(role: GraphParameterRole) -> &'static str {
    match role {
        GraphParameterRole::InputProjectionWeight => "input_projection_weight",
        GraphParameterRole::BlockNormalizationScale => "block_normalization_scale",
        GraphParameterRole::BlockUpProjectionWeight => "block_up_projection_weight",
        GraphParameterRole::BlockGateProjectionWeight => "block_gate_projection_weight",
        GraphParameterRole::BlockDownProjectionWeight => "block_down_projection_weight",
        GraphParameterRole::FinalNormalizationScale => "final_normalization_scale",
        GraphParameterRole::OutputProjectionWeight => "output_projection_weight",
        GraphParameterRole::OutputProjectionBias => "output_projection_bias",
    }
}
