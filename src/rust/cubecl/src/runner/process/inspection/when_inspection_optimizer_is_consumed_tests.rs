//! Descriptor/state-only diagnostics require independent generation and cannot imply ledger/load authority.
use crate::engine::optimizer_reset_test_support::reset_configuration;
use crate::optimizer::{
    OptimizerStateLoadError,
    load_test_support::{OptimizerStateLoadFixture, load_fixture},
};
use crate::runner::diagnostic_snapshot::{OrdinaryEngineSnapshot, OrdinaryOptimizerSnapshot};
use cubecl::cpu::CpuDevice;
use kamerton_configuration::{AdmittedConfiguration, OptimizerVariant};
use kamerton_cryptography::sha256_hex;
use kamerton_diagnostics::{
    DiagnosticInspectionRequest, ReadOnlyDiagnosticEngineSnapshot,
    ReadOnlyDiagnosticOptimizerSnapshot,
};
use kamerton_tensorpack::{
    TensorName, TensorPackResourceBudget, TensorRecord, decode_tensorpack, encode_tensorpack,
};
use std::error::Error;

fn configuration(
    dtype: &str,
    variant: OptimizerVariant,
) -> Result<AdmittedConfiguration, Box<dyn Error>> {
    let bytes = String::from_utf8(reset_configuration(64, 170, variant)?.serialize()?)?
        .replace(
            "\"compute_dtype\":\"fp32\"",
            &format!("\"compute_dtype\":\"{dtype}\""),
        )
        .replace(
            "\"storage_dtype\":\"fp32\"",
            &format!("\"storage_dtype\":\"{dtype}\""),
        );
    Ok(AdmittedConfiguration::admit(
        bytes.as_bytes(),
        bytes.len() as u64,
        &sha256_hex(bytes.as_bytes()),
    )?)
}

fn decode(
    configuration: &AdmittedConfiguration,
    fixture: &OptimizerStateLoadFixture,
    generation: &str,
    snapshot: bool,
) -> Result<crate::optimizer::InspectedOptimizerState, OptimizerStateLoadError> {
    crate::optimizer::inspect_state(
        configuration,
        (
            &fixture.descriptor_bytes,
            fixture.descriptor_bytes.len() as u64,
            &sha256_hex(&fixture.descriptor_bytes),
        ),
        &fixture.state_bytes,
        generation,
        snapshot,
    )
}

#[test]
fn should_observe_both_moment_layouts_without_runtime_work_when_optimizer_evidence_is_joined()
-> Result<(), Box<dyn Error>> {
    // Given: both optimizer layouts under every existing stored dtype case.
    // When: each case joins its authenticated fresh state to the independent bare fingerprint.
    for variant in [
        OptimizerVariant::AdamW32,
        OptimizerVariant::HybridBlockwiseAdamW8Bit,
    ] {
        for dtype in ["fp32", "bf16"] {
            inspect_optimizer(dtype, variant)?;
        }
    }
    // Then: the helper checks actual layout metrics and no inspection transfers.
    Ok(())
}

fn inspect_optimizer(dtype: &str, variant: OptimizerVariant) -> Result<(), Box<dyn Error>> {
    // Given: exact native checkpoint parameters and an independently prepared canonical fresh state pair.
    let state = crate::runner::when_training_state_is_composed_tests::training_from_configuration(
        &cubecl::Device::Cpu(CpuDevice),
        configuration(dtype, variant)?,
    )?;
    let configuration = state.configuration();
    let parameters = crate::dump_state(state.engine())?;
    let engine = OrdinaryEngineSnapshot::capture(
        configuration,
        (
            parameters.bytes(),
            parameters.artifact().byte_count(),
            parameters.artifact().sha256(),
        ),
    )?;
    let generation = engine.parameter_generation_id();
    let fixture = load_fixture(configuration, generation)?;
    crate::transfer_observation::take();
    // When: the immutable pair joins the independently computed bare fingerprint without any ledger bytes.
    let captured = decode(configuration, &fixture, generation, false)?;
    assert_eq!(captured.update_count()?, 0);
    let optimizer = OrdinaryOptimizerSnapshot::capture(
        configuration,
        captured,
        generation,
        &sha256_hex(&fixture.descriptor_bytes),
        &sha256_hex(&fixture.state_bytes),
    )?;
    let inspection = kamerton_diagnostics::inspect(DiagnosticInspectionRequest::new(
        configuration,
        &engine,
        Some(&optimizer),
    ))?;
    // Then: optimizer metrics are observed, q8 codebook presence follows actual layout, and inspection transfers nothing.
    assert!(inspection.metrics().iter().any(|metric| {
        metric
            .field()
            .field_id()
            .ends_with("per_weight_block.moment_norms")
            && metric.raw_numbers().is_some()
    }));
    assert_eq!(
        optimizer.first_moment_codebook().is_some(),
        variant == OptimizerVariant::HybridBlockwiseAdamW8Bit
    );
    assert_eq!(optimizer.parameter_generation_id(), generation);
    assert_eq!(crate::transfer_observation::take(), Default::default());
    reject_copies(configuration, fixture, generation)?;
    Ok(())
}

fn changed_state(
    fixture: &OptimizerStateLoadFixture,
    name: &str,
    payload: &[u8],
) -> Result<OptimizerStateLoadFixture, Box<dyn Error>> {
    let mut copy = fixture.clone();
    let bytes = &copy.state_bytes;
    let mut records = decode_tensorpack(
        bytes,
        &sha256_hex(bytes),
        TensorPackResourceBudget::new(bytes.len() as u64, u32::MAX, bytes.len() as u64),
    )?;
    let index = records
        .iter()
        .position(|record| record.name().as_str() == name)
        .ok_or("record")?;
    let record = &records[index];
    records[index] = TensorRecord::new(
        TensorName::parse(name)?,
        record.data_type(),
        record.dimensions().to_vec(),
        payload.to_vec(),
    )?;
    copy.replace_state(encode_tensorpack(records)?)?;
    Ok(copy)
}

fn reject_copies(
    configuration: &AdmittedConfiguration,
    fixture: OptimizerStateLoadFixture,
    generation: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: fresh, updated, foreign-generation and corrupted descriptor/state pairs.
    let advanced = changed_state(
        &fixture,
        "optimizer_state.update_count",
        &1_u64.to_le_bytes(),
    )?;
    let mut foreign = fixture.clone();
    foreign.replace_outer_authority(
        configuration.configuration_sha256(),
        configuration
            .optimizer_configuration()
            .ok_or("optimizer")?
            .optimizer_variant(),
        &"0".repeat(64),
    )?;
    let mut wrong_configuration = fixture.clone();
    wrong_configuration.replace_outer_authority(
        &"0".repeat(64),
        configuration
            .optimizer_configuration()
            .ok_or("optimizer")?
            .optimizer_variant(),
        generation,
    )?;
    let mut corrupt = fixture.clone();
    corrupt.state_bytes[0] ^= 1;
    let mut malformed = fixture.clone();
    malformed.replace_descriptor(b"{}".to_vec());
    let cases = [
        (
            &advanced,
            false,
            OptimizerStateLoadError::ParameterGenerationMismatch,
        ),
        (
            &foreign,
            true,
            OptimizerStateLoadError::ParameterGenerationMismatch,
        ),
        (
            &wrong_configuration,
            true,
            OptimizerStateLoadError::CompatibilityMismatch("configuration_sha256"),
        ),
        (&malformed, true, OptimizerStateLoadError::InvalidDescriptor),
    ];
    for (copy, authority, expected) in cases {
        // When: only the independent generation port can authorize a later state.
        let error = decode(configuration, copy, generation, authority)
            .err()
            .ok_or("accepted invalid pair")?;
        // Then: every well-formed mismatch refuses, while a saved snapshot generation permits an update count.
        assert_eq!(error, expected);
    }
    assert_eq!(
        decode(configuration, &advanced, generation, true)?.update_count()?,
        1
    );
    assert!(matches!(
        decode(configuration, &corrupt, generation, true),
        Err(OptimizerStateLoadError::TensorPack(_))
    ));
    assert_eq!(crate::transfer_observation::take(), Default::default());
    Ok(())
}
