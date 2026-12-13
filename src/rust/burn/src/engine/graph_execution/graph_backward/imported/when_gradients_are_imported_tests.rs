//! Host-only boundary controls. Flex uploads test representation, not ROCm execution.

use super::import_gradients;
use crate::engine::{
    BurnEngineStateError, BurnParameterInitializationError, dump_state, initialize,
};
use kamerton_configuration::ParameterShapePlan;
use kamerton_contracts::v1::ElementDataType;
use kamerton_tensorpack::{TensorName, TensorRecord, encode_tensorpack, tensorpack_sha256};
use std::error::Error;

#[test]
fn should_import_complete_fp32_payload_without_forward_or_reverse() -> Result<(), Box<dyn Error>> {
    // Given: an explicit host-only owner and its canonical fp32 payload, with no forward tape.
    let configuration = crate::engine::when_engine_initialization_is_exercised_tests::configuration_with_dimensions(2, 2, 3, 1, 2, true)?;
    let engine = initialize(
        &configuration,
        &crate::test_support::initialization_input(7)?,
    )?;
    let saved = dump_state(&engine)?;
    // When: the same complete inventory enters the explicit imported-gradient boundary.
    let gradients = import_gradients(
        &engine,
        saved.bytes(),
        saved.artifact().sha256(),
        "original-batch",
    )?;
    // Then: each uploaded tensor is actual fp32 with its exact logical shape and original values.
    assert_eq!(gradients.len(), engine.parameter_registry().len());
    assert_eq!(
        gradients.source_parameter_generation_id(),
        engine.parameter_generation_id()
    );
    assert_eq!(gradients.batch_identity(), "original-batch");
    assert_eq!(
        gradients.configuration_sha256(),
        configuration.configuration_sha256()
    );
    let mut transaction = burn::tensor::Transaction::default();
    for entry in gradients.entries() {
        assert_eq!(entry.tensor().data_type(), burn::tensor::DType::F32);
        transaction = entry.tensor().register(transaction);
    }
    let values = transaction.try_execute()?;
    assert_eq!(values.len(), gradients.len());
    for (actual, expected) in values.iter().zip(gradients.entries()) {
        assert_eq!(actual.as_slice::<f32>()?, expected.values());
        assert_eq!(
            actual.shape().as_slice(),
            expected
                .shape()
                .dimensions()
                .iter()
                .map(|&value| value as usize)
                .collect::<Vec<_>>()
                .as_slice()
        );
    }
    assert!(engine.activation_cache().is_none());
    Ok(())
}

#[test]
fn should_refuse_malformed_inventory_and_nonfinite_values_before_upload()
-> Result<(), Box<dyn Error>> {
    // Given: a valid host-only owner, and fully reauthenticated invalid payloads.
    let configuration =
        crate::engine::when_engine_initialization_is_exercised_tests::configuration()?;
    let engine = initialize(
        &configuration,
        &crate::test_support::initialization_input(7)?,
    )?;
    let plan = ParameterShapePlan::new(configuration.model_configuration());
    let mut records = Vec::new();
    for index in 0..plan.parameter_count() {
        let descriptor = plan.descriptor(index)?;
        let values = vec![f32::NAN; descriptor.shape().element_count() as usize];
        records.push(TensorRecord::new(
            TensorName::parse(descriptor.canonical_name())?,
            ElementDataType::Binary32,
            descriptor.shape().dimensions().to_vec(),
            values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect(),
        )?);
    }
    let payload = encode_tensorpack(records)?;
    // When: import the authenticated nonfinite gradient payload.
    let observed = import_gradients(&engine, &payload, &tensorpack_sha256(&payload), "batch");
    // Then: reject before upload or owner mutation, as with the adjacent inventory failures.
    assert!(matches!(
        observed,
        Err(BurnEngineStateError::ParameterMaterialization(
            BurnParameterInitializationError::NonFiniteValue
        ))
    ));
    let incomplete = encode_tensorpack(vec![])?;
    assert!(matches!(
        import_gradients(
            &engine,
            &incomplete,
            &tensorpack_sha256(&incomplete),
            "batch"
        ),
        Err(BurnEngineStateError::ParameterInventoryMismatch)
    ));
    assert!(matches!(
        import_gradients(&engine, b"broken", &tensorpack_sha256(b"broken"), "batch"),
        Err(BurnEngineStateError::TensorPack(_))
    ));
    assert!(engine.activation_cache().is_none());
    Ok(())
}
