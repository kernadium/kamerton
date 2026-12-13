//! The production reset-material provider: request authentication and the served slices.

use std::error::Error;

use cubecl::cpu::CpuDevice;
use kamerton_configuration::OptimizerVariant;
use kamerton_contracts::v1::optimizer_reset_slice_sha256;

use super::when_training_state_is_composed_tests::training_state;
use super::{CubeClResetMaterialProvider, CubeClTrainingAdoptionError};
use crate::engine::materialize_neuron_reset_weights;
use crate::engine::test_support::next_generation;
use crate::optimizer::{
    OptimizerResetAuthorityValues, OptimizerResetCoordinate, OptimizerResetError,
    OptimizerResetMaterialProvider, OptimizerResetMaterialRequest, OptimizerResetSelection,
    RESET_CONFIGURATION_IDENTITY, neuron_reset_prng_identity,
};

#[test]
fn should_serve_only_its_own_state_when_a_reset_material_request_is_authenticated()
-> Result<(), Box<dyn Error>> {
    // Given: one training state, its provider, a request for the state's own authority, and
    // copies naming another configuration, generation, seed, lineage or PRNG-001 identity.
    let state = training_state(
        &cubecl::Device::Cpu(CpuDevice),
        2,
        3,
        OptimizerVariant::AdamW32,
    )?;
    let generation = state.engine().parameter_generation_id().as_str().to_owned();
    let lineage = state.initialization_record().sha256()?;
    let seed = format!("0x{:016x}", state.initialization_record().parameter_seed());
    let other = "f".repeat(64);
    let base = OptimizerResetAuthorityValues {
        configuration_identity: RESET_CONFIGURATION_IDENTITY,
        configuration_sha256: state.configuration().configuration_sha256(),
        current_parameter_generation_id: &generation,
        parameter_seed_identity: &seed,
        generation_ledger_sha256: &other,
        initialization_event_identity_sha256: &lineage,
        action_identity_sha256: &other,
        policy_identity_sha256: None,
        neuron_reset_prng_id: neuron_reset_prng_identity()?,
    };
    assert_ne!(base.neuron_reset_prng_id, other.as_str());
    let requests = foreign_requests(base, &other);
    let selection = vec![OptimizerResetSelection::new(
        OptimizerResetCoordinate::new(0, 1),
        1,
        1,
    )];
    let provider = CubeClResetMaterialProvider::new(
        state.configuration(),
        state.initialization_record(),
        &generation,
    );

    // When: the provider materializes each request.
    let served = requests.map(|values| {
        provider
            .materialize(&OptimizerResetMaterialRequest::new(
                values,
                selection.clone(),
            ))
            .is_ok()
    });

    // Then: only the state's own request is served.
    assert_eq!(
        served,
        [true, false, false, false, false, false, false, false]
    );
    Ok(())
}

fn foreign_requests<'a>(
    base: OptimizerResetAuthorityValues<'a>,
    other: &'a str,
) -> [OptimizerResetAuthorityValues<'a>; 8] {
    [
        base,
        OptimizerResetAuthorityValues {
            configuration_identity: "other",
            ..base
        },
        OptimizerResetAuthorityValues {
            configuration_sha256: other,
            ..base
        },
        OptimizerResetAuthorityValues {
            current_parameter_generation_id: other,
            ..base
        },
        OptimizerResetAuthorityValues {
            parameter_seed_identity: "0x0000000000000001",
            ..base
        },
        OptimizerResetAuthorityValues {
            initialization_event_identity_sha256: other,
            ..base
        },
        OptimizerResetAuthorityValues {
            neuron_reset_prng_id: "unknown_neuron_reset_law_v1",
            ..base
        },
        OptimizerResetAuthorityValues {
            // A digest-shaped value is not a consumed semantic PRNG meaning either.
            neuron_reset_prng_id: other,
            ..base
        },
    ]
}

#[test]
fn should_reset_neurons_with_the_engine_slices_when_the_production_provider_serves_a_reset()
-> Result<(), Box<dyn Error>> {
    // Given: one training state and its production provider.
    let state = training_state(
        &cubecl::Device::Cpu(CpuDevice),
        2,
        3,
        OptimizerVariant::AdamW32,
    )?;
    let generation = state.engine().parameter_generation_id().as_str().to_owned();
    let provider = CubeClResetMaterialProvider::new(
        state.configuration(),
        state.initialization_record(),
        &generation,
    );

    // When: one cohort reset is prepared with it.
    let candidate = state.prepare_optimizer_reset(
        &[OptimizerResetCoordinate::new(0, 1)],
        (&"a".repeat(64), None),
        &provider,
        &next_generation("provided-reset")?,
    )?;

    // Then: the event binds exactly the engine's PRNG-001 slices for that cohort.
    let slices = candidate.publication().event().selected_slices();
    let slice = slices.first().ok_or("slice")?;
    let weights = materialize_neuron_reset_weights(
        state.configuration().model_configuration(),
        state.initialization_record().parameter_seed(),
        (0, 1),
        slice.selection().neuron_reset_generation(),
    )?;
    assert_eq!(
        [
            slice.up_projection_row_sha256(),
            slice.gate_projection_row_sha256(),
            slice.down_projection_column_sha256(),
        ],
        [
            optimizer_reset_slice_sha256("blocks.00000000.up_projection.weight", weights.up_row()),
            optimizer_reset_slice_sha256(
                "blocks.00000000.gate_projection.weight",
                weights.gate_row()
            ),
            optimizer_reset_slice_sha256(
                "blocks.00000000.down_projection.weight",
                weights.down_column()
            ),
        ]
    );
    Ok(())
}

#[test]
fn should_refuse_every_invalid_selection_when_a_reset_is_prepared() -> Result<(), Box<dyn Error>> {
    // Given: one training state (one block of three intermediate units), its production provider,
    // and selections that are empty, unordered, duplicated or outside the model.
    let state = training_state(
        &cubecl::Device::Cpu(CpuDevice),
        2,
        3,
        OptimizerVariant::AdamW32,
    )?;
    let generation = state.engine().parameter_generation_id().as_str().to_owned();
    let provider = CubeClResetMaterialProvider::new(
        state.configuration(),
        state.initialization_record(),
        &generation,
    );
    let next = next_generation("refused-reset")?;
    let at = OptimizerResetCoordinate::new;
    let selections = [
        vec![],
        vec![at(0, 2), at(0, 1)],
        vec![at(0, 1), at(0, 1)],
        vec![at(1, 0)],
        vec![at(0, 3)],
    ];

    // When: a reset is prepared for each selection.
    let action = "a".repeat(64);
    let refused = selections.map(|selection| {
        matches!(
            state.prepare_optimizer_reset(&selection, (&action, None), &provider, &next),
            Err(CubeClTrainingAdoptionError::OptimizerReset(
                OptimizerResetError::InvalidSelection
            ))
        )
    });

    // Then: each is refused as an invalid selection.
    assert_eq!(refused, [true; 5]);
    Ok(())
}
