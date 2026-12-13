//! Compatible target admission preserves exact source artifacts and ordinary lineage.

use super::persistence_test_support::{
    adam_fixture, admitted_configuration, descriptor, hybrid_fixture, initialization_record,
    load_exact,
};
use super::{OptimizerStateBindings, OptimizerStateCodecError, dump_state, load_state};
use crate::configuration::{AdmittedConfiguration, ParameterShapePlan};
use kamerton_cryptography::sha256_hex;
use rstest::rstest;
use std::error::Error;

fn changed_configuration(
    base: &AdmittedConfiguration,
    before: &str,
    after: &str,
) -> Result<AdmittedConfiguration, Box<dyn Error>> {
    let original = String::from_utf8(base.serialize()?)?;
    let changed = original.replace(before, after);
    assert_ne!(changed, original);
    Ok(AdmittedConfiguration::admit(
        changed.as_bytes(),
        changed.len() as u64,
        &sha256_hex(changed.as_bytes()),
    )?)
}

#[rstest]
#[case::learning_rate("\"learning_rate\":0.0010000000474974513", "\"learning_rate\":0.5")]
#[case::weight_decay("\"weight_decay\":0.10000000149011612", "\"weight_decay\":0.5")]
#[case::epsilon(
    "\"optimizer_epsilon\":9.99999993922529e-9",
    "\"optimizer_epsilon\":0.25"
)]
#[case::workload(
    "\"workload_configuration\":null",
    "\"workload_configuration\":{\"batch_size\":7,\"loss_identity\":\"mean_squared_error\"}"
)]
#[case::engine("\"engine_id\":\"none\"", "\"engine_id\":\"other\"")]
#[case::backend("\"backend_id\":\"none\"", "\"backend_id\":\"other\"")]
#[case::provider("\"provider_id\":\"none\"", "\"provider_id\":\"other\"")]
#[case::configuration("scen001_adamw32_mse_biasless_fp32", "different_configuration")]
#[case::target("\"target_id\":\"none\"", "\"target_id\":\"other\"")]
#[case::device("\"device_id\":\"none\"", "\"device_id\":\"other\"")]
#[case::compute("\"compute_dtype\":\"fp32\"", "\"compute_dtype\":\"bf16\"")]
#[case::accumulation("\"accumulation_dtype\":\"fp64\"", "\"accumulation_dtype\":\"fp32\"")]
#[case::storage("\"storage_dtype\":\"fp32\"", "\"storage_dtype\":\"bf16\"")]
#[case::materialization(
    "\"materialization_permission\":\"none\"",
    "\"materialization_permission\":\"other\""
)]
fn should_preserve_source_bytes_and_provenance_when_only_compatible_policy_changes(
    #[case] before: &str,
    #[case] after: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: authenticated AdamW32 state and a target with one continuation-compatible difference.
    let fixture = adam_fixture()?;
    let source_configuration = admitted_configuration(&fixture.plan, fixture.configuration)?;
    let target = changed_configuration(&source_configuration, before, after)?;
    let bindings = OptimizerStateBindings::new(&fixture.plan, &target, &fixture.source)?;
    // When: resume and save occur without an optimizer apply or reset.
    let resumed = load_exact(&bindings, &fixture.dump)?;
    let saved = dump_state(&bindings, &resumed, &initialization_record(&fixture.plan)?)?;
    // Then: all three source members and producer identity remain exact, despite a new target hash.
    assert_ne!(
        target.configuration_sha256(),
        source_configuration.configuration_sha256()
    );
    assert_eq!(saved, fixture.dump);
    assert_eq!(
        descriptor(&saved)?.configuration_sha256(),
        source_configuration.configuration_sha256()
    );
    assert_eq!(
        resumed
            .optimizer_state()
            .source_state_configuration_sha256(),
        Some(source_configuration.configuration_sha256())
    );
    assert_eq!(
        resumed.neuron_reset_generation_ledger(),
        fixture.candidate.neuron_reset_generation_ledger()
    );
    Ok(())
}

#[test]
fn should_preserve_hybrid_codes_and_scales_on_compatible_resume() -> Result<(), Box<dyn Error>> {
    // Given: hybrid persisted codes/scales and a changed step epsilon.
    let fixture = hybrid_fixture()?;
    let base = admitted_configuration(&fixture.plan, fixture.configuration)?;
    let target = changed_configuration(
        &base,
        "\"optimizer_epsilon\":9.99999993922529e-9",
        "\"optimizer_epsilon\":0.25",
    )?;
    let bindings = OptimizerStateBindings::new(&fixture.plan, &target, &fixture.source)?;
    // When: compatibility admission is followed by an unchanged save.
    let resumed = load_exact(&bindings, &fixture.dump)?;
    let repeated = dump_state(&bindings, &resumed, &initialization_record(&fixture.plan)?)?;
    // Then: storage bytes are retained exactly; no lossy decode/re-encode fixed-point condition is introduced.
    assert_eq!(repeated, fixture.dump);
    Ok(())
}

#[rstest]
#[case::model("\"rms_epsilon\":0.000001", "\"rms_epsilon\":0.5", "model_sha256")]
#[case::variant(
    "\"optimizer_variant\":\"adamw32\"",
    "\"optimizer_variant\":\"hybrid_blockwise_adamw8bit\"",
    "optimizer_variant"
)]
#[case::beta_one("\"beta_one\":0.8999999761581421", "\"beta_one\":0.5", "beta_one")]
#[case::beta_two("\"beta_two\":0.949999988079071", "\"beta_two\":0.5", "beta_two")]
fn should_name_first_incompatible_target_field_without_adopting_state(
    #[case] before: &str,
    #[case] after: &str,
    #[case] field: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: a valid stored record and a separately admitted incompatible target.
    let fixture = adam_fixture()?;
    let base = admitted_configuration(&fixture.plan, fixture.configuration)?;
    let target = changed_configuration(&base, before, after)?;
    let target_plan = ParameterShapePlan::new(target.model_configuration());
    let bindings = OptimizerStateBindings::new(&target_plan, &target, &fixture.source)?;
    // When: the exact current projection is compared in its declared order.
    let observed = load_exact(&bindings, &fixture.dump);
    // Then: a typed named incompatibility is distinct from corrupt persisted data.
    assert!(
        matches!(observed, Err(OptimizerStateCodecError::CompatibilityMismatch(actual)) if actual == field)
    );
    assert_eq!(
        dump_state(
            &fixture.bindings()?,
            &fixture.candidate,
            &initialization_record(&fixture.plan)?
        )?,
        fixture.dump
    );
    Ok(())
}

#[test]
fn should_refuse_a_different_seed_record_without_replacing_source_lineage()
-> Result<(), Box<dyn Error>> {
    // Given: the same model with another independently authenticated ordinary seed lineage.
    let fixture = adam_fixture()?;
    let wrong_record =
        crate::test_support::initialization_record(fixture.plan.model_configuration(), 9)?;
    // When: current state is resumed using that different lineage.
    let observed = load_state(
        &fixture.bindings()?,
        &fixture.dump,
        fixture.dump.descriptor_bytes().len() as u64,
        &sha256_hex(fixture.dump.descriptor_bytes()),
        &wrong_record,
    );
    // Then: initialization cannot silently replace the consumed ledger root.
    assert!(matches!(
        observed,
        Err(OptimizerStateCodecError::InitializationLineageMismatch)
    ));
    let resumed = load_exact(&fixture.bindings()?, &fixture.dump)?;
    assert_eq!(
        dump_state(
            &fixture.bindings()?,
            &resumed,
            &initialization_record(&fixture.plan)?
        )?,
        fixture.dump
    );
    Ok(())
}

#[test]
fn should_compare_model_before_betas_when_multiple_target_fields_differ()
-> Result<(), Box<dyn Error>> {
    // Given: target model and both beta products differ from the persisted continuation contract.
    let fixture = adam_fixture()?;
    let base = admitted_configuration(&fixture.plan, fixture.configuration)?;
    let changed = changed_configuration(&base, "\"rms_epsilon\":0.000001", "\"rms_epsilon\":0.5")?;
    let changed = changed_configuration(
        &changed,
        "\"beta_one\":0.8999999761581421",
        "\"beta_one\":0.5",
    )?;
    let plan = ParameterShapePlan::new(changed.model_configuration());
    // When: compatibility admission is attempted.
    let result = load_exact(
        &OptimizerStateBindings::new(&plan, &changed, &fixture.source)?,
        &fixture.dump,
    );
    // Then: the earliest declared unequal field is reported.
    assert!(matches!(
        result,
        Err(OptimizerStateCodecError::CompatibilityMismatch(
            "model_sha256"
        ))
    ));
    Ok(())
}
