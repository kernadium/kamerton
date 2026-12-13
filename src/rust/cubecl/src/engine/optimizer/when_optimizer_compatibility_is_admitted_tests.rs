//! Current optimizer compatibility and unchanged source provenance through the resident host route.

use super::test_support::{initialization_configuration, initialization_input, next_generation};
use super::{CubeClGraphTarget, InitializedCubeClEngine, backward, forward, initialize};
use crate::optimizer::load_test_support::{
    OptimizerStateLoadFixture, load_fixture, training_configuration,
};
use crate::optimizer::{
    OptimizerFreezeSelection, OptimizerStateDump, OptimizerStateDumpError,
    OptimizerStateLoadCandidate, OptimizerStateLoadError, OptimizerStepError, dump_state,
    load_state,
};
use crate::{CubeClOptimizerAllocationPort, CubeClOptimizerState, apply_step};
use cubecl::cpu::CpuDevice;
use kamerton_configuration::{AdmittedConfiguration, OptimizerVariant};
use kamerton_contracts::v1::TensorShape;
use kamerton_cryptography::sha256_hex;
use std::error::Error;

struct Fixture {
    configuration: AdmittedConfiguration,
    engine: InitializedCubeClEngine,
    artifacts: OptimizerStateLoadFixture,
}

impl Fixture {
    fn new(variant: OptimizerVariant) -> Result<Self, Box<dyn Error>> {
        let width = if variant == OptimizerVariant::AdamW32 {
            2
        } else {
            64
        };
        let configuration = training_configuration(width, width, variant)?;
        let engine = initialize(
            &cubecl::Device::Cpu(CpuDevice),
            &initialization_configuration(&configuration)?,
            &initialization_input(0)?,
        )?;
        let mut artifacts =
            load_fixture(&configuration, engine.parameter_generation_id().as_str())?;
        artifacts.make_nonzero()?;
        Ok(Self {
            configuration,
            engine,
            artifacts,
        })
    }

    fn load(
        &self,
        configuration: &AdmittedConfiguration,
    ) -> Result<
        OptimizerStateLoadCandidate<crate::CubeClOptimizerAllocation>,
        OptimizerStateLoadError,
    > {
        load_state(
            configuration,
            self.engine.parameter_registry(),
            self.artifacts
                .artifacts()
                .map_err(|_| OptimizerStateLoadError::InvalidDescriptor)?,
            &CubeClOptimizerAllocationPort::new(&self.engine),
        )
    }

    fn dump(
        &self,
        configuration: &AdmittedConfiguration,
        state: &CubeClOptimizerState,
        ledger: &crate::optimizer::OptimizerNeuronResetGenerationLedger,
    ) -> Result<OptimizerStateDump, OptimizerStateDumpError> {
        dump_state(
            configuration,
            self.engine.parameter_registry(),
            state,
            ledger,
            &CubeClOptimizerAllocationPort::new(&self.engine),
        )
    }
}

fn changed(
    configuration: &AdmittedConfiguration,
    before: &str,
    after: &str,
) -> Result<AdmittedConfiguration, Box<dyn Error>> {
    let original = String::from_utf8(configuration.serialize()?)?;
    let bytes = original.replace(before, after);
    assert_ne!(bytes, original, "{before}");
    Ok(AdmittedConfiguration::admit(
        bytes.as_bytes(),
        bytes.len() as u64,
        &sha256_hex(bytes.as_bytes()),
    )?)
}

fn compatible_changes() -> [(&'static str, &'static str); 16] {
    [
        (
            "\"learning_rate\":0.009999999776482582",
            "\"learning_rate\":0.5",
        ),
        (
            "\"weight_decay\":0.10000000149011612",
            "\"weight_decay\":0.5",
        ),
        (
            "\"optimizer_epsilon\":9.99999993922529e-9",
            "\"optimizer_epsilon\":0.5",
        ),
        ("\"batch_size\":1", "\"batch_size\":2"),
        ("mean_squared_error", "softmax_cross_entropy"),
        ("\"engine_id\":\"none\"", "\"engine_id\":\"other\""),
        ("\"backend_id\":\"none\"", "\"backend_id\":\"other\""),
        ("\"provider_id\":\"none\"", "\"provider_id\":\"other\""),
        ("scen001_adamw32_mse_biasless_fp32", "another_configuration"),
        ("\"target_id\":\"none\"", "\"target_id\":\"other\""),
        ("\"device_id\":\"none\"", "\"device_id\":\"other\""),
        ("\"compute_dtype\":\"fp32\"", "\"compute_dtype\":\"bf16\""),
        (
            "\"accumulation_dtype\":\"fp64\"",
            "\"accumulation_dtype\":\"fp32\"",
        ),
        ("\"storage_dtype\":\"fp32\"", "\"storage_dtype\":\"bf16\""),
        (
            "\"materialization_permission\":\"none\"",
            "\"materialization_permission\":\"other\"",
        ),
        (
            "\"workload_configuration\":{\"batch_size\":1,\"loss_identity\":\"mean_squared_error\"}",
            "\"workload_configuration\":null",
        ),
    ]
}

#[test]
fn should_preserve_exact_descriptor_when_compatible_target_policy_or_execution_changes()
-> Result<(), Box<dyn Error>> {
    // Given: authenticated nonzero resident-state inputs for each mandatory optimizer representation.
    for variant in [
        OptimizerVariant::AdamW32,
        OptimizerVariant::HybridBlockwiseAdamW8Bit,
    ] {
        let fixture = Fixture::new(variant)?;
        let before = super::dump_state(&fixture.engine)?.bytes().to_vec();
        // When: each allowed policy/workload/execution change is admitted by the checkpoint boundary.
        for (source, replacement) in compatible_changes() {
            let target = changed(&fixture.configuration, source, replacement)?;
            let loaded = fixture.load(&target)?;
            let dumped = fixture.dump(
                &target,
                loaded.optimizer_state(),
                loaded.neuron_reset_ledger(),
            )?;
            // Then: no loaded bytes or producer provenance are relabeled to the different target.
            assert_ne!(
                target.configuration_sha256(),
                fixture.configuration.configuration_sha256()
            );
            assert_eq!(
                loaded.optimizer_state().source_state_configuration_sha256(),
                Some(fixture.configuration.configuration_sha256())
            );
            assert_eq!(
                dumped.descriptor_bytes(),
                fixture.artifacts.descriptor_bytes
            );
            assert_eq!(
                dumped.state_tensorpack_bytes(),
                fixture.artifacts.state_bytes
            );
            assert_eq!(
                dumped.neuron_reset_ledger_bytes(),
                fixture.artifacts.ledger_bytes
            );
            assert_eq!(super::dump_state(&fixture.engine)?.bytes(), before);
        }
    }
    Ok(())
}

#[test]
fn should_name_first_incompatible_field_before_live_plan_or_payload_decode()
-> Result<(), Box<dyn Error>> {
    // Given: a truthful descriptor with malformed state bytes and separately incompatible target values.
    let mut fixture = Fixture::new(OptimizerVariant::AdamW32)?;
    let prior = fixture.load(&fixture.configuration)?;
    let before = fixture.dump(
        &fixture.configuration,
        prior.optimizer_state(),
        prior.neuron_reset_ledger(),
    )?;
    let mut bytes = fixture.artifacts.state_bytes.clone();
    bytes[0] ^= 0xff;
    fixture.artifacts.replace_state(bytes)?;
    let mutations = [
        ("\"model_width\":2", "\"model_width\":3", "model_sha256"),
        (
            "\"optimizer_variant\":\"adamw32\"",
            "\"optimizer_variant\":\"hybrid_blockwise_adamw8bit\"",
            "optimizer_variant",
        ),
        (
            "\"beta_one\":0.8999999761581421",
            "\"beta_one\":0.5",
            "beta_one",
        ),
        (
            "\"beta_two\":0.9990000128746033",
            "\"beta_two\":0.5",
            "beta_two",
        ),
    ];
    // When: persisted compatibility is compared before the incompatible target plan or malformed records.
    for (source, replacement, field) in mutations {
        let target = changed(&fixture.configuration, source, replacement)?;
        let target = if field != "beta_two" {
            changed(
                &target,
                "\"beta_two\":0.9990000128746033",
                "\"beta_two\":0.25",
            )?
        } else {
            target
        };
        // Then: the first field is stable, and no failed load changes the retained prior owner.
        assert_eq!(
            fixture.load(&target).err(),
            Some(OptimizerStateLoadError::CompatibilityMismatch(field))
        );
        let after = fixture.dump(
            &fixture.configuration,
            prior.optimizer_state(),
            prior.neuron_reset_ledger(),
        )?;
        assert_eq!(before.descriptor_bytes(), after.descriptor_bytes());
        assert_eq!(
            before.state_tensorpack_bytes(),
            after.state_tensorpack_bytes()
        );
    }
    Ok(())
}

#[test]
fn should_refuse_malformed_projection_before_incompatible_target_is_considered()
-> Result<(), Box<dyn Error>> {
    // Given: a changed target model and a truthfully reidentified descriptor with a forged inner digest.
    let mut fixture = Fixture::new(OptimizerVariant::AdamW32)?;
    let target = changed(
        &fixture.configuration,
        "\"model_width\":2",
        "\"model_width\":3",
    )?;
    let projection =
        kamerton_configuration::OptimizerStateCompatibility::derive(&fixture.configuration)?;
    let bytes = String::from_utf8(fixture.artifacts.descriptor_bytes.clone())?
        .replace(&projection.sha256()?, &"f".repeat(64));
    fixture.artifacts.replace_descriptor(bytes.into_bytes());
    // When: the native load boundary sees both persisted malformation and live incompatibility.
    let observed = fixture.load(&target);
    // Then: authentication-failing persisted state wins before model comparison and device allocation.
    assert_eq!(
        observed.err(),
        Some(OptimizerStateLoadError::InvalidDescriptor)
    );
    Ok(())
}

#[test]
fn should_refuse_relabeling_loaded_beta_history_when_checkpoint_target_changes()
-> Result<(), Box<dyn Error>> {
    // Given: one nonzero loaded state and a target that changes a retained beta-product identity.
    let fixture = Fixture::new(OptimizerVariant::AdamW32)?;
    let loaded = fixture.load(&fixture.configuration)?;
    let target = changed(
        &fixture.configuration,
        "\"beta_one\":0.8999999761581421",
        "\"beta_one\":0.5",
    )?;
    let before = fixture.dump(
        &fixture.configuration,
        loaded.optimizer_state(),
        loaded.neuron_reset_ledger(),
    )?;
    // When: the caller tries to dump existing history under the incompatible projection.
    let observed = fixture.dump(
        &target,
        loaded.optimizer_state(),
        loaded.neuron_reset_ledger(),
    );
    // Then: no checkpoint candidate is exposed and the source descriptor/state remain exact.
    assert_eq!(
        observed.err(),
        Some(OptimizerStateDumpError::Artifact(
            OptimizerStateLoadError::CompatibilityMismatch("beta_one")
        ))
    );
    let after = fixture.dump(
        &fixture.configuration,
        loaded.optimizer_state(),
        loaded.neuron_reset_ledger(),
    )?;
    assert_eq!(before.descriptor_bytes(), after.descriptor_bytes());
    assert_eq!(
        before.state_tensorpack_bytes(),
        after.state_tensorpack_bytes()
    );
    Ok(())
}

#[test]
fn should_publish_target_descriptor_only_after_successful_native_mutation()
-> Result<(), Box<dyn Error>> {
    // Given: loaded source state and a target that changes only the admitted learning rate.
    let mut fixture = Fixture::new(OptimizerVariant::AdamW32)?;
    let target = changed(
        &fixture.configuration,
        "\"learning_rate\":0.009999999776482582",
        "\"learning_rate\":0.5",
    )?;
    let loaded = fixture.load(&target)?;
    let gradients = gradients_for_step(&mut fixture.engine, &target)?;
    let freeze = OptimizerFreezeSelection::new(target.model_configuration(), &[])?;
    // When: a real successful resident update consumes that authenticated source history.
    let candidate = apply_step(
        &fixture.engine,
        target.optimizer_configuration().ok_or("optimizer")?,
        (gradients.gradient_registry(), loaded.optimizer_state()),
        &freeze,
        &next_generation("when_optimizer_compatibility_is_admitted_tests:1")?,
    )?;
    let next = dump_state(
        &target,
        candidate.parameter_registry(),
        candidate.optimizer_state(),
        loaded.neuron_reset_ledger(),
        &CubeClOptimizerAllocationPort::new(&fixture.engine),
    )?;
    // Then: the new descriptor names the target while the consumed source provenance is still retained.
    let descriptor = std::str::from_utf8(next.descriptor_bytes())?;
    assert!(descriptor.contains(&format!(
        "\"configuration_sha256\":\"{}\"",
        target.configuration_sha256()
    )));
    assert_eq!(
        candidate
            .optimizer_state()
            .source_state_configuration_sha256(),
        Some(fixture.configuration.configuration_sha256())
    );
    assert_eq!(
        loaded.optimizer_state().source_state_configuration_sha256(),
        Some(fixture.configuration.configuration_sha256())
    );
    let changed_beta = changed(
        &target,
        "\"beta_one\":0.8999999761581421",
        "\"beta_one\":0.5",
    )?;
    assert_eq!(
        apply_step(
            &fixture.engine,
            changed_beta.optimizer_configuration().ok_or("optimizer")?,
            (gradients.gradient_registry(), loaded.optimizer_state()),
            &freeze,
            &next_generation("when_optimizer_compatibility_is_admitted_tests:2")?,
        )
        .err(),
        Some(OptimizerStepError::CompatibilityMismatch("beta_one"))
    );
    assert_eq!(
        dump_state(
            &changed_beta,
            candidate.parameter_registry(),
            candidate.optimizer_state(),
            loaded.neuron_reset_ledger(),
            &CubeClOptimizerAllocationPort::new(&fixture.engine)
        )
        .err(),
        Some(OptimizerStateDumpError::Artifact(
            OptimizerStateLoadError::CompatibilityMismatch("beta_one")
        ))
    );
    Ok(())
}

fn gradients_for_step(
    engine: &mut InitializedCubeClEngine,
    target: &AdmittedConfiguration,
) -> Result<super::CubeClGraphBackwardResult, Box<dyn Error>> {
    let shape = TensorShape::new(&[1, 2])?;
    let output = forward(
        engine,
        *target.workload_configuration().ok_or("workload")?,
        &shape,
        &[0.25, -0.5],
        "compatible-step",
    )?;
    Ok(backward(
        engine,
        &output,
        &CubeClGraphTarget::MeanSquaredError {
            shape: &shape,
            values: &[0.0, 0.0],
        },
        "compatible-step",
    )?)
}
