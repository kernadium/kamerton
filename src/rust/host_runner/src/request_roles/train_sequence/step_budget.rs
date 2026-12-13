//! Exact shape-derived single-record TensorPack extent admission for `train` step pairs.
//!
//! Each `step_NNNNNNNN_input` and `step_NNNNNNNN_target` artifact is decoded as exactly one
//! canonical TENSORPACK-001 record whose encoded byte length is fixed by the admitted model and
//! workload configuration. Refusing any declared `byte_count` other than that exact extent at
//! route admission prevents inflated multi-pair declarations (e.g., `K <= 2045` x 16 MiB) on
//! every host and `wasm32` target before any file is opened.

use super::super::{RequestDispatchError, forward_request};
use kamerton_configuration::AdmittedConfiguration;
use kamerton_contracts::v1::{EngineRequest, train_step_role};

pub(crate) const STEP_BYTE_COUNT_DIFFERS: &str =
    "declared train step byte count differs from shape extent";

fn parse_decimal_u64(text: &str) -> Option<u64> {
    if text.is_empty() || !text.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    text.parse::<u64>().ok()
}

/// Refuses as usage when any declared `step_NNNNNNNN_{input,target}` artifact has a missing,
/// malformed, or non-exact `byte_count` relative to the configuration's canonical single-record
/// TensorPack extent.
pub(crate) fn require_exact_step_extents(
    request: &EngineRequest,
    configuration: &AdmittedConfiguration,
) -> Result<(), RequestDispatchError> {
    let invalid = || RequestDispatchError::InvalidTrainingRequest(STEP_BYTE_COUNT_DIFFERS);
    let (input_extent, target_extent) =
        forward_request::input_target_extents(configuration).map_err(|_| invalid())?;
    let target_extent = target_extent.ok_or_else(invalid)?;
    for artifact in request.inputs() {
        if let Some((_, is_input)) = train_step_role(artifact.name()) {
            let expected = if is_input {
                input_extent
            } else {
                target_extent
            };
            let declared = parse_decimal_u64(artifact.byte_count()).ok_or_else(invalid)?;
            if declared != expected {
                return Err(invalid());
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod when_step_byte_budget_is_bounded_tests {
    use super::*;
    use crate::request_roles::train_sequence::when_train_sequence_is_admitted_tests::{
        cyclic_inputs_for, training_request_with, valid_outputs,
    };
    use kamerton_configuration::{
        AdmittedConfiguration, ConfigurationRecord, LossIdentity, WorkloadConfiguration,
        serialize_configuration, test_support::TRAINING,
    };
    use kamerton_contracts::v1::{ArtifactReference, ElementDataType};
    use kamerton_cryptography::sha256_hex;
    use kamerton_tensorpack::{TensorName, TensorRecord, encode_tensorpack};
    use rstest::rstest;
    use std::error::Error;

    fn configuration_for_loss(loss: LossIdentity) -> Result<Vec<u8>, Box<dyn Error>> {
        let base =
            AdmittedConfiguration::admit(TRAINING, TRAINING.len() as u64, &sha256_hex(TRAINING))?;
        let batch_size = base
            .workload_configuration()
            .ok_or("workload absent")?
            .batch_size();
        Ok(serialize_configuration(&ConfigurationRecord::new(
            *base.model_configuration(),
            base.optimizer_configuration().copied(),
            base.execution_configuration().clone(),
            Some(WorkloadConfiguration::new(batch_size, Some(loss))?),
        ))?)
    }

    fn encode_canonical_step_pair(
        configuration: &AdmittedConfiguration,
        loss: LossIdentity,
    ) -> Result<(Vec<u8>, Vec<u8>), Box<dyn Error>> {
        let model = configuration.model_configuration();
        let batch = u64::try_from(
            configuration
                .workload_configuration()
                .ok_or("workload")?
                .batch_size(),
        )?;
        let input_width = u64::try_from(model.input_width())?;
        let output_width = u64::try_from(model.output_width())?;
        let encoded_input = encode_tensorpack(vec![TensorRecord::new(
            TensorName::parse("input")?,
            ElementDataType::Binary32,
            vec![batch, input_width],
            vec![0_u8; usize::try_from(batch * input_width * 4)?],
        )?])?;
        let encoded_target = match loss {
            LossIdentity::MeanSquaredError => encode_tensorpack(vec![TensorRecord::new(
                TensorName::parse("target")?,
                ElementDataType::Binary32,
                vec![batch, output_width],
                vec![0_u8; usize::try_from(batch * output_width * 4)?],
            )?])?,
            LossIdentity::SoftmaxCrossEntropy => encode_tensorpack(vec![TensorRecord::new(
                TensorName::parse("target")?,
                ElementDataType::Unsigned32,
                vec![batch],
                vec![0_u8; usize::try_from(batch * 4)?],
            )?])?,
        };
        Ok((encoded_input, encoded_target))
    }

    fn with_mutated_step_byte_count(
        request: &EngineRequest,
        config_bytes: &[u8],
        role: &str,
        byte_count: &str,
    ) -> Result<EngineRequest, Box<dyn Error>> {
        let mut inputs = request.inputs().to_vec();
        for slot in &mut inputs {
            if slot.name() == role {
                *slot = ArtifactReference::new(
                    slot.name().into(),
                    slot.contract_id().into(),
                    slot.media_type().into(),
                    slot.path().into(),
                    byte_count.into(),
                    slot.sha256().into(),
                );
            }
        }
        training_request_with(config_bytes, inputs, valid_outputs())
    }

    #[rstest]
    #[case::mse(LossIdentity::MeanSquaredError)]
    #[case::softmax_ce(LossIdentity::SoftmaxCrossEntropy)]
    fn should_admit_only_exact_shape_derived_step_extents_matching_canonical_tensorpack(
        #[case] loss: LossIdentity,
    ) -> Result<(), Box<dyn Error>> {
        // Given: an admitted configuration and real canonical single-record TensorPack encodings.
        let config_bytes = configuration_for_loss(loss)?;
        let configuration = AdmittedConfiguration::admit(
            &config_bytes,
            config_bytes.len() as u64,
            &sha256_hex(&config_bytes),
        )?;
        let (encoded_input, encoded_target) = encode_canonical_step_pair(&configuration, loss)?;
        let exact_request = training_request_with(
            &config_bytes,
            cyclic_inputs_for(&configuration, &[("1", "2"), ("3", "4")], None)?,
            valid_outputs(),
        )?;
        // When: exact extents match the canonical TensorPack byte counts and each step is perturbed.
        let (input_extent, target_extent) =
            forward_request::input_target_extents(&configuration).map_err(|_| "extents absent")?;
        let target_extent = target_extent.ok_or("target extent absent")?;
        assert_eq!(input_extent, encoded_input.len() as u64);
        assert_eq!(target_extent, encoded_target.len() as u64);
        assert_eq!(
            require_exact_step_extents(&exact_request, &configuration),
            Ok(())
        );
        for (role, exact) in [
            ("step_00000000_input", input_extent),
            ("step_00000000_target", target_extent),
        ] {
            for mutated in [
                (exact - 1).to_string(),
                (exact + 1).to_string(),
                "0".to_owned(),
                (16 * 1024 * 1024_u64).to_string(),
                u64::MAX.to_string(),
                "999999999999999999999999".to_owned(),
                "-1".to_owned(),
                "abc".to_owned(),
                String::new(),
            ] {
                let bad =
                    with_mutated_step_byte_count(&exact_request, &config_bytes, role, &mutated)?;
                // Then: every off-by-one, inflated, malformed, or overflowing byte_count refuses.
                assert_eq!(
                    require_exact_step_extents(&bad, &configuration),
                    Err(RequestDispatchError::InvalidTrainingRequest(
                        STEP_BYTE_COUNT_DIFFERS
                    )),
                    "{loss:?} {role} byte_count={mutated}"
                );
            }
        }
        Ok(())
    }
}
