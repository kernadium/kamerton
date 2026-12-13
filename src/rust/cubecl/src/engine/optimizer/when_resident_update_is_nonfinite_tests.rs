//! Device-status rejection after earlier private writes preserves every live state owner.
use super::optimizer_reset_test_support::reset_configuration;
use super::registry::HostParameter;
use super::test_support::next_generation;
use super::{CubeClGradientRegistry, dump_state};
use crate::optimizer::{OptimizerFreezeSelection, OptimizerStepError};
use crate::{CubeClOptimizerAllocationPort, CubeClTrainingAdoptionError, CubeClTrainingState};
use cubecl::cpu::CpuDevice;
use kamerton_configuration::{AdmittedConfiguration, OptimizerVariant};
use kamerton_cryptography::sha256_hex;
use std::error::Error;

#[test]
fn should_reject_nonfinite_candidate_atomically_without_parameter_readback()
-> Result<(), Box<dyn Error>> {
    // Given: each optimizer and storage mode has already adopted one resident update.
    // When: each existing optimizer and storage case executes its nonfinite candidate control.
    for variant in [
        OptimizerVariant::AdamW32,
        OptimizerVariant::HybridBlockwiseAdamW8Bit,
    ] {
        for dtype in ["fp32", "bf16"] {
            reject_after_update(variant, dtype)?;
        }
    }
    // Then: the helper verifies unchanged live owners and successful clean recovery for every case.
    Ok(())
}

fn reject_after_update(variant: OptimizerVariant, dtype: &str) -> Result<(), Box<dyn Error>> {
    let width = if variant == OptimizerVariant::AdamW32 {
        2
    } else {
        64
    };
    let bytes = String::from_utf8(reset_configuration(width, width, variant)?.serialize()?)?
        .replace(
            "\"compute_dtype\":\"fp32\"",
            &format!("\"compute_dtype\":\"{dtype}\""),
        )
        .replace(
            "\"storage_dtype\":\"fp32\"",
            &format!("\"storage_dtype\":\"{dtype}\""),
        )
        .into_bytes();
    let configuration =
        AdmittedConfiguration::admit(&bytes, bytes.len() as u64, &sha256_hex(&bytes))?;
    let mut state =
        crate::runner::when_training_state_is_composed_tests::training_from_configuration(
            &cubecl::Device::Cpu(CpuDevice),
            configuration,
        )?;
    let clean = gradients(&state, 0.0)?;
    let freeze = OptimizerFreezeSelection::new(state.configuration().model_configuration(), &[])?;
    let first = state.prepare_optimizer_step(
        &clean,
        &freeze,
        &next_generation("resident-before-failure")?,
    )?;
    state.adopt_optimizer_step(first)?;
    assert!(state.engine().parameter_fingerprint().is_none());
    let before = snapshot(&state)?;
    let generation = state.engine().parameter_generation_id().clone();
    let fingerprint = state.engine().parameter_fingerprint().cloned();
    let nonfinite_gradients = gradients(&state, f32::MAX)?;
    crate::transfer_observation::take();
    // When: earlier candidates are written privately, but the final device status refuses.
    let candidate = state.prepare_optimizer_step(
        &nonfinite_gradients,
        &freeze,
        &next_generation("nonfinite-candidate")?,
    );
    let reads = crate::transfer_observation::take();
    // Then: no full parameter or moment readback, no adopted state, no stale fingerprint claim.
    assert!(
        matches!(
            candidate,
            Err(CubeClTrainingAdoptionError::OptimizerStep(
                OptimizerStepError::NonFinite(_)
            ))
        ),
        "{variant:?}/{dtype}"
    );
    let expected_uploads = match variant {
        OptimizerVariant::AdamW32 => 1,
        OptimizerVariant::HybridBlockwiseAdamW8Bit => 3,
    };
    assert_eq!(
        reads,
        crate::transfer_observation::Counts {
            host_uploads: expected_uploads,
            ..Default::default()
        }
    );
    assert_eq!(state.engine().parameter_generation_id(), &generation);
    assert_eq!(state.engine().parameter_fingerprint(), fingerprint.as_ref());
    assert_eq!(snapshot(&state)?, before);
    // A clean candidate after rejection must still adopt from the same live source epoch.
    let clean = gradients(&state, 0.0)?;
    let next_generation = next_generation("resident-after-failure")?;
    let next = state.prepare_optimizer_step(&clean, &freeze, &next_generation)?;
    state.adopt_optimizer_step(next)?;
    assert_eq!(state.engine().parameter_generation_id(), &next_generation);
    assert!(state.engine().parameter_fingerprint().is_none());
    Ok(())
}

fn gradients(
    state: &CubeClTrainingState,
    last_value: f32,
) -> Result<CubeClGradientRegistry, Box<dyn Error>> {
    let parameters = state.engine().parameter_registry();
    let host = parameters
        .entries()
        .iter()
        .enumerate()
        .map(|(index, entry)| {
            let value = if index + 1 == parameters.len() {
                last_value
            } else {
                0.0
            };
            HostParameter::new(
                entry.descriptor().clone(),
                vec![value; entry.shape().element_count() as usize],
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(CubeClGradientRegistry::from_host(
        state.engine().client(),
        parameters,
        host,
    )?)
}

fn snapshot(state: &CubeClTrainingState) -> Result<Vec<Vec<u8>>, Box<dyn Error>> {
    let parameters = dump_state(state.engine())?.into_parts().0;
    let (descriptor, moments, ledger, _, _) = crate::optimizer::dump_state(
        state.configuration(),
        state.engine().parameter_registry(),
        state.optimizer_state(),
        state.neuron_reset_ledger(),
        &CubeClOptimizerAllocationPort::new(state.engine()),
    )?
    .into_parts();
    Ok(vec![parameters, descriptor, moments, ledger])
}
