//! CPU-only production material controls against retained reset-slice identities.

use super::*;
use crate::optimizer::{
    OptimizerResetAuthorityValues, OptimizerResetCoordinate, OptimizerResetSelection,
};
use kamerton_configuration::{
    configuration_sha256, neuron_reset_prng_identity, parse_configuration, validate_configuration,
};
use kamerton_contracts::v1::OPTIMIZER_RESET_CONFIGURATION_IDENTITY as RESET_CONFIGURATION_IDENTITY;
use std::error::Error;

fn configuration() -> Result<AdmittedConfiguration, Box<dyn Error>> {
    let bytes = crate::test_support::golden::read_current_golden_artifact(
        std::path::Path::new(crate::test_support::REPOSITORY_ROOT),
        "1a",
        "bf16",
        "configuration",
    )?;
    Ok(validate_configuration(parse_configuration(
        &bytes,
        bytes.len() as u64,
        &configuration_sha256(&bytes),
    )?)?)
}

#[rstest::rstest]
#[case::up_row(
    4,
    OptimizerResetTensorAxis::Row,
    "8b8bb0776eab884a57bd2ed86d755e6b4e76424d3c3b2a50ac78da1b945c9fa9"
)]
#[case::gate_row(
    5,
    OptimizerResetTensorAxis::Row,
    "14d3e33ff77f052c132e695c79116a96856305fb93efa3ab4f7e061c71872fbf"
)]
#[case::down_column(
    6,
    OptimizerResetTensorAxis::Column,
    "3b1f0d7c0342e3e1ee30db895ce2f1de80875728da616645902e81e9ab402aee"
)]
fn should_match_retained_reset_slice_digests_without_device_execution(
    #[case] ordinal: u64,
    #[case] axis: OptimizerResetTensorAxis,
    #[case] expected: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: the retained golden model, seed 0x123, block 1 / intermediate 169 / generation 1.
    let configuration = configuration()?;
    let initialization =
        crate::test_support::initialization_record(&configuration, &"a".repeat(64))?;
    let provider = MaterialProvider {
        configuration: &configuration,
        initialization: &initialization,
        generation: &"a".repeat(64),
    };
    let plan = ParameterShapePlan::new(configuration.model_configuration());
    // When: traverse each selected engine-owned tensor slice.
    let tensor = provider.tensor(&plan, (ordinal, 169), 1, axis)?;
    let descriptor = plan.matrix_descriptor(ordinal)?;
    let values = kamerton_contracts::v1::decode_optimizer_reset_tensor_material(
        tensor,
        descriptor.canonical_name(),
        axis,
        169,
        64,
    )?;
    // Then: its material has the existing exact retained slice digest.
    assert_eq!(
        kamerton_contracts::v1::optimizer_reset_slice_sha256(descriptor.canonical_name(), &values),
        expected
    );
    Ok(())
}

#[test]
fn should_require_all_provider_authorities_before_materializing() -> Result<(), Box<dyn Error>> {
    // Given: exact immutable provider authority, with one selected model coordinate.
    let configuration = configuration()?;
    let generation = "a".repeat(64);
    let other = "b".repeat(64);
    let initialization = crate::test_support::initialization_record(&configuration, &generation)?;
    let lineage = initialization.sha256()?;
    let provider = MaterialProvider {
        configuration: &configuration,
        initialization: &initialization,
        generation: &generation,
    };
    let base = OptimizerResetAuthorityValues {
        configuration_identity: RESET_CONFIGURATION_IDENTITY,
        configuration_sha256: configuration.configuration_sha256(),
        current_parameter_generation_id: &generation,
        parameter_seed_identity: "0x0000000000000123",
        generation_ledger_sha256: &other,
        initialization_event_identity_sha256: &lineage,
        action_identity_sha256: &other,
        policy_identity_sha256: None,
        neuron_reset_prng_id: neuron_reset_prng_identity()?,
    };
    let values = [
        base,
        OptimizerResetAuthorityValues {
            configuration_identity: "other",
            ..base
        },
        OptimizerResetAuthorityValues {
            configuration_sha256: &other,
            ..base
        },
        OptimizerResetAuthorityValues {
            current_parameter_generation_id: &other,
            ..base
        },
        OptimizerResetAuthorityValues {
            parameter_seed_identity: "0x0000000000000000",
            ..base
        },
        OptimizerResetAuthorityValues {
            initialization_event_identity_sha256: &other,
            ..base
        },
        OptimizerResetAuthorityValues {
            neuron_reset_prng_id: "unknown_neuron_reset_law_v1",
            ..base
        },
        OptimizerResetAuthorityValues {
            neuron_reset_prng_id: &other,
            ..base
        },
    ];
    // When: request material under each independent authority mutation.
    for (index, values) in values.into_iter().enumerate() {
        let request = OptimizerResetMaterialRequest::new(
            values,
            vec![OptimizerResetSelection::new(
                OptimizerResetCoordinate::new(0, 1),
                1,
                1,
            )],
        );
        let observed = provider.materialize(&request).is_ok();
        // Then: only the exact joined authority can draw material, without fallback.
        assert_eq!(observed, index == 0, "{index}");
    }
    Ok(())
}
