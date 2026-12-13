//! Wire provenance selects the exact artifact roles read by each frozen native formula.
use super::{
    operation_failure::OperationFailure,
    snapshot_json::{array, content},
};
use kamerton_contracts::v1::{ArtifactReference, ProtocolJsonValue};
use kamerton_diagnostics::DiagnosticMetric;

const PARAMETERS: &[&str] = &["parameters"];
const CACHE: &[&str] = &["activation_cache", "activation_cache_report"];
const GRADIENTS: &[&str] = &["gradient_snapshot", "gradient_snapshot_report"];
const CAPTURE: &[&str] = &["diagnostic_capture", "diagnostic_capture_report"];
const OPTIMIZER: &[&str] = &["optimizer_state", "optimizer_state_tensorpack"];

pub(super) fn project(
    metric: &DiagnosticMetric,
    block_count: u64,
    inputs: &[ArtifactReference],
) -> Result<ProtocolJsonValue, OperationFailure> {
    let groups = dependencies(metric, block_count)?;
    let mut identities = Vec::new();
    for group in groups {
        for role in group {
            let input = inputs
                .iter()
                .find(|input| input.name() == *role)
                .ok_or_else(|| OperationFailure::failed("observed formula artifact absent"))?;
            identities.push(input);
        }
    }
    identities.sort_by_key(|input| input.name());
    Ok(array(identities.into_iter().map(content)))
}

fn dependencies(
    metric: &DiagnosticMetric,
    block_count: u64,
) -> Result<Vec<&'static [&'static str]>, OperationFailure> {
    let field = metric
        .field()
        .field_id()
        .strip_prefix("diagnostics.raw.v1.")
        .ok_or_else(|| OperationFailure::failed("unknown diagnostic field namespace"))?;
    if field.starts_with("per_layer.")
        && field.ends_with("_count")
        && metric.subject_id().primary_ordinal() == block_count
    {
        return Ok(vec![]);
    }
    formula_dependencies(field)
}

fn formula_dependencies(field: &str) -> Result<Vec<&'static [&'static str]>, OperationFailure> {
    Ok(match field {
        "per_neuron.activation_statistics"
        | "per_neuron.zero_fraction"
        | "per_neuron.near_zero_fraction"
        | "per_neuron.gate_open_rate"
        | "per_layer.activation_norm"
        | "per_layer.dead_neuron_count"
        | "per_layer.saturation_count" => vec![CACHE],
        "per_neuron.gradient_statistics" | "per_layer.gradient_norm" => vec![CAPTURE],
        "per_neuron.contribution_score" => vec![PARAMETERS, CACHE],
        "per_neuron.error_correlation_score" | "per_layer.high_error_neuron_count" => {
            vec![CACHE, CAPTURE]
        }
        "per_weight_block.absolute_mean" | "per_weight_block.absolute_max" => {
            vec![PARAMETERS, GRADIENTS]
        }
        "per_layer.weight_norm" => vec![PARAMETERS],
        "per_weight_block.moment_norms" => vec![OPTIMIZER],
        "per_weight_block.update_to_weight_ratio"
        | "per_weight_block.quantization_error"
        | "per_layer.update_norm" => vec![PARAMETERS, GRADIENTS, OPTIMIZER],
        _ => {
            return Err(OperationFailure::failed(
                "unknown diagnostic formula evidence",
            ));
        }
    })
}
