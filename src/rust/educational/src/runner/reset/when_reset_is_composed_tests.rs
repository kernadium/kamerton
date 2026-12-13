//! Complete native reset publication bytes and paired owner adoption, without process lineage inference.

use super::super::optimizer::native_optimizer_test_support::{binary32, snapshot};
use super::super::snapshot::snapshot_json::{field, string};
use super::super::training::when_train_step_is_composed_tests::loaded;
use super::native_reset::{PreparedReset, ResetAction, ResetResult};
use crate::configuration::{
    AdmittedConfiguration, ConfigurationRecord, OptimizerVariant, serialize_configuration,
};
use crate::{engine, optimizer};
use kamerton_cryptography::sha256_hex;
use rstest::rstest;
use std::error::Error;

#[rstest]
#[case::fp32_adamw(false, false)]
#[case::bf16_adamw(true, false)]
#[case::fp32_hybrid(false, true)]
#[case::bf16_hybrid(true, true)]
fn should_publish_exact_native_reset_state_when_complete_in_memory_authority_advances_twice(
    #[case] bf16: bool,
    #[case] hybrid: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: one authenticated native owner pair and the ordinary record owning its unchanged seed.
    let variant = if hybrid {
        OptimizerVariant::HybridBlockwiseAdamW8Bit
    } else {
        OptimizerVariant::AdamW32
    };
    let mut fixture = loaded(variant, bf16)?;
    fixture.configuration = configuration(&fixture.configuration)?;
    let coordinates = [optimizer::OptimizerResetCoordinate::new(0, 0)];
    let source_configuration = fixture
        .optimizer
        .optimizer_state()
        .source_state_configuration_sha256()
        .ok_or("source")?
        .to_owned();
    // When: two real native resets advance the same exact slice with complete owner authority.
    for generation in 1..=2 {
        let before = snapshot(&fixture)?;
        let action = if generation == 1 {
            "c".repeat(64)
        } else {
            "d".repeat(64)
        };
        let prepared = PreparedReset::prepare(
            &fixture.engine,
            &fixture.optimizer,
            &fixture.initialization_record,
            &fixture.configuration,
            ResetAction {
                coordinates: &coordinates,
                ledger: before.1.neuron_reset_generation_ledger_bytes(),
                request_sha256: &action,
            },
        )?;
        let result = prepared.adopt(&mut fixture.engine, &mut fixture.optimizer)?;
        // Then: five captures match actual owners, event/ledger generations join, and update_count never advances.
        let after = snapshot(&fixture)?;
        assert_capture(
            &result,
            before.0.artifact().parameter_generation_id().as_str(),
            &after,
        )?;
        assert_counts(&fixture, generation);
        assert_ne!(
            before.0.artifact().parameter_generation_id(),
            after.0.artifact().parameter_generation_id()
        );
        assert_ne!(
            fixture.engine.parameter_generation_id(),
            fixture
                .engine
                .parameter_registry()
                .parameter_fingerprint_sha256()
        );
        assert!(fixture.engine.activation_cache().is_none());
        assert_eq!(
            result.source_configuration_sha256,
            if generation == 1 {
                source_configuration.as_str()
            } else {
                fixture.configuration.configuration_sha256()
            }
        );
        assert_material(&fixture, generation)?;
    }
    Ok(())
}

fn assert_counts(
    fixture: &super::super::optimizer::native_optimizer_test_support::SnapshotFixture,
    generation: u32,
) {
    assert_eq!(
        fixture
            .optimizer
            .optimizer_state()
            .cohort_ages()
            .update_count(),
        0
    );
    assert_eq!(
        fixture.optimizer.neuron_reset_generation_ledger().entries()[0].neuron_reset_generation(),
        generation
    );
}

fn assert_capture(
    result: &ResetResult,
    incoming_generation: &str,
    after: &(
        engine::EngineStateDump,
        optimizer::OptimizerStateArtifactPayloads,
    ),
) -> Result<(), Box<dyn Error>> {
    assert_eq!(result.members.len(), 5);
    let member = |name| {
        result
            .members
            .iter()
            .find(|(role, _)| *role == name)
            .map(|(_, bytes)| bytes.as_slice())
            .ok_or("member")
    };
    assert_eq!(member("next_parameters")?, after.0.bytes());
    assert_eq!(member("next_optimizer_state")?, after.1.descriptor_bytes());
    assert_eq!(
        member("next_optimizer_state_tensorpack")?,
        after.1.state_tensorpack_bytes()
    );
    assert_eq!(
        member("next_neuron_reset_ledger")?,
        after.1.neuron_reset_generation_ledger_bytes()
    );
    let event = super::super::json_parser::parse_json(member("neuron_reset_event")?)?;
    assert_eq!(
        event
            .object_members()
            .ok_or("event")?
            .iter()
            .map(|(name, _)| name.as_ref())
            .collect::<Vec<_>>(),
        [
            "action_identity_sha256",
            "file_format_versions",
            "initialization_event_identity_sha256",
            "optimizer_variant",
            "parameter_seed",
            "policy_identity_sha256",
            "post_neuron_reset_generation_ledger_sha256",
            "post_parameter_generation_id",
            "pre_neuron_reset_generation_ledger_sha256",
            "pre_parameter_generation_id",
            "protocol_versions",
            "schema",
            "selected_slices",
            "spec_versions",
        ]
    );
    assert_eq!(
        field(&event, "pre_parameter_generation_id")?,
        string(incoming_generation)
    );
    assert_eq!(
        field(&event, "post_parameter_generation_id")?,
        string(after.0.artifact().parameter_generation_id().as_str())
    );
    assert_eq!(
        field(&event, "post_neuron_reset_generation_ledger_sha256")?,
        string(sha256_hex(member("next_neuron_reset_ledger")?))
    );
    Ok(())
}

fn assert_material(
    fixture: &super::super::optimizer::native_optimizer_test_support::SnapshotFixture,
    generation: u32,
) -> Result<(), Box<dyn Error>> {
    let material = engine::materialize_neuron_reset_weights(
        fixture.configuration.model_configuration(),
        fixture.initialization_record.parameter_seed(),
        0,
        0,
        generation,
    )?;
    for (name, expected) in [
        ("blocks.00000000.up_projection.weight", material.up_row()),
        (
            "blocks.00000000.gate_projection.weight",
            material.gate_row(),
        ),
        (
            "blocks.00000000.down_projection.weight",
            material.down_column(),
        ),
    ] {
        let entry = fixture
            .engine
            .parameter_registry()
            .entries()
            .iter()
            .find(|entry| entry.canonical_name() == name)
            .ok_or("parameter")?;
        assert_eq!(entry.values(), expected);
    }
    Ok(())
}

#[test]
fn should_retain_complete_live_state_when_a_prepared_reset_becomes_stale()
-> Result<(), Box<dyn Error>> {
    // Given: two separately prepared complete candidates from the same authenticated incoming pair.
    let mut fixture = loaded(OptimizerVariant::AdamW32, false)?;
    fixture.configuration = configuration(&fixture.configuration)?;
    let before = snapshot(&fixture)?;
    let coordinates = [optimizer::OptimizerResetCoordinate::new(0, 0)];
    let prepare = || {
        PreparedReset::prepare(
            &fixture.engine,
            &fixture.optimizer,
            &fixture.initialization_record,
            &fixture.configuration,
            ResetAction {
                coordinates: &coordinates,
                ledger: before.1.neuron_reset_generation_ledger_bytes(),
                request_sha256: &"a".repeat(64),
            },
        )
    };
    let first = prepare()?;
    let stale = prepare()?;
    first.adopt(&mut fixture.engine, &mut fixture.optimizer)?;
    let input = binary32(1.0)?;
    let workload = crate::configuration::WorkloadConfiguration::new(
        1,
        Some(crate::configuration::LossIdentity::MeanSquaredError),
    )?;
    engine::forward(
        &mut fixture.engine,
        workload,
        &input.view()?,
        "retained",
        crate::kernels::EducationalExecutionProfile::Binary32Diagnostic,
    )?;
    let retained = snapshot(&fixture)?;
    // When: the stale candidate attempts paired adoption after a complete first reset and new graph capture.
    let observed = stale.adopt(&mut fixture.engine, &mut fixture.optimizer);
    // Then: parameters, all optimizer bytes and the current live activation authority stay unchanged.
    assert!(observed.is_err());
    assert_eq!(snapshot(&fixture)?, retained);
    assert!(fixture.engine.activation_cache().is_some());
    Ok(())
}

#[test]
fn should_retain_both_native_owners_when_reset_ledger_does_not_join() -> Result<(), Box<dyn Error>>
{
    // Given: a complete source pair but canonical ledger bytes from no authenticated source history.
    let mut fixture = loaded(OptimizerVariant::AdamW32, false)?;
    fixture.configuration = configuration(&fixture.configuration)?;
    let before = snapshot(&fixture)?;
    let coordinates = [optimizer::OptimizerResetCoordinate::new(0, 0)];
    // When: the reset owner authenticates the wrong ledger before materialization or staging.
    let observed = PreparedReset::prepare(
        &fixture.engine,
        &fixture.optimizer,
        &fixture.initialization_record,
        &fixture.configuration,
        ResetAction {
            coordinates: &coordinates,
            ledger: b"{}",
            request_sha256: &"a".repeat(64),
        },
    );
    // Then: neither live domain changes or produces a completed reset value.
    assert!(observed.is_err());
    assert_eq!(snapshot(&fixture)?, before);
    Ok(())
}

pub(in crate::runner) fn configuration(
    source: &AdmittedConfiguration,
) -> Result<AdmittedConfiguration, Box<dyn Error>> {
    let record = ConfigurationRecord::new(
        *source.model_configuration(),
        source.optimizer_configuration().copied(),
        source.execution_configuration().clone(),
        None,
    );
    let bytes = serialize_configuration(&record)?;
    Ok(AdmittedConfiguration::admit(
        &bytes,
        bytes.len() as u64,
        &sha256_hex(&bytes),
    )?)
}
