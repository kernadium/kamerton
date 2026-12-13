//! rust_educational-owned retained source interpretation, not a fixture dispatcher or numerical evaluator.

use super::selftest_fixture::{FixtureInventory, field, text};
use crate::configuration::{AdmittedConfiguration, LossIdentity};
use crate::data_type::{Tensor, TensorElement};
use crate::kernels::EducationalExecutionProfile;
use kamerton_contracts::v1::{ElementDataType, ProtocolJsonValue};
pub(in crate::runner) use kamerton_host_runner::selftest::artifacts::{
    RetainedArtifact, records, require_inventory,
};

/// Projects the canonical missing-binding reason from original authenticated requirement IDs.
/// This is a record prerequisite check: no floor resolution, arithmetic or accuracy judgment.
pub(in crate::runner) fn unresolved_envelopes(
    asset: &RetainedArtifact,
) -> Result<ProtocolJsonValue, String> {
    kamerton_contracts::v1::unresolved_selftest_envelopes(&asset.bytes, &asset.reference)
        .map_err(|error| format!("rust_educational {error}"))
}

pub(in crate::runner) fn configuration(
    inventory: &FixtureInventory,
    manifest: &ProtocolJsonValue,
) -> Result<AdmittedConfiguration, String> {
    let artifact = RetainedArtifact::load(inventory, manifest, "configuration")?;
    let configuration = AdmittedConfiguration::admit(
        &artifact.bytes,
        artifact.bytes.len() as u64,
        artifact.reference.sha256(),
    )
    .map_err(|error| error.to_string())?;
    let mode = text(field(manifest, "numeric_mode")?)?;
    let dtype = configuration.execution_configuration().compute_data_type();
    if !matches!(
        (dtype, mode),
        (crate::configuration::NumericDataType::Bfloat16, "bf16")
            | (crate::configuration::NumericDataType::Float32, "fp32")
    ) {
        return Err("rust_educational retained configuration numeric mode differs".into());
    }
    Ok(configuration)
}

pub(in crate::runner) fn profile(mode: &str) -> Result<EducationalExecutionProfile, String> {
    match mode {
        "bf16" => Ok(EducationalExecutionProfile::BFloat16Conformance),
        "fp32" => Ok(EducationalExecutionProfile::Binary32Diagnostic),
        _ => Err("rust_educational retained numeric mode is not admitted".into()),
    }
}

pub(in crate::runner) fn tensor(
    inventory: &FixtureInventory,
    manifest: &ProtocolJsonValue,
    role: &str,
) -> Result<Tensor<f32>, String> {
    logical_tensor(
        inventory,
        manifest,
        role,
        ElementDataType::Binary32,
        f32::from_le_bytes,
    )
}

pub(in crate::runner) fn target(
    inventory: &FixtureInventory,
    manifest: &ProtocolJsonValue,
    configuration: &AdmittedConfiguration,
) -> Result<super::super::forward::forward_tensors::ForwardTarget, String> {
    use super::super::forward::forward_tensors::ForwardTarget;
    match configuration
        .workload_configuration()
        .and_then(|workload| workload.loss_identity())
    {
        Some(LossIdentity::MeanSquaredError) => Ok(ForwardTarget::MeanSquaredError(tensor(
            inventory,
            manifest,
            "logical_target",
        )?)),
        Some(LossIdentity::SoftmaxCrossEntropy) => {
            Ok(ForwardTarget::SoftmaxCrossEntropy(logical_tensor(
                inventory,
                manifest,
                "logical_target",
                ElementDataType::Unsigned32,
                u32::from_le_bytes,
            )?))
        }
        None => Err("retained graph loss is absent".into()),
    }
}

fn logical_tensor<Element: TensorElement>(
    inventory: &FixtureInventory,
    manifest: &ProtocolJsonValue,
    role: &str,
    dtype: ElementDataType,
    decode: fn([u8; 4]) -> Element,
) -> Result<Tensor<Element>, String> {
    let artifact = RetainedArtifact::load(inventory, manifest, role)?;
    let mut records = records(&artifact.bytes)?;
    let record = records
        .pop()
        .filter(|_| records.is_empty())
        .ok_or("logical tensor source closure differs")?;
    if record.data_type() != dtype {
        return Err(if dtype == ElementDataType::Binary32 {
            "logical tensor source is not FP32"
        } else {
            "logical class target source is not U32"
        }
        .into());
    }
    let values = record
        .payload()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| decode(*word))
        .collect();
    Tensor::new(values, record.shape().clone()).map_err(|error| error.to_string())
}
