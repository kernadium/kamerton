//! Actual Burn composition witness, independent of its reported completion counter.

use super::*;
use kamerton_contracts::v1::{
    ArtifactReference, ElementDataType, EngineRequestValues, OutputDeclaration, TensorShape,
    parse_json,
};
use kamerton_cryptography::sha256_hex;
use kamerton_tensorpack::{TensorName, TensorRecord, encode_tensorpack};
use std::error::Error;

pub(in crate::process) fn bf16_cpu_parameters_fixture() -> Result<
    (
        AdmittedConfiguration,
        crate::engine::InitializedBurnEngine,
        Vec<u8>,
    ),
    Box<dyn Error>,
> {
    let route = super::super::execution::admitted_cpu_execution("bf16");
    let configuration = super::super::resident_observation::configuration(&route)?;
    let engine = crate::engine::initialize_selected_unregistered(
        &configuration,
        &crate::test_support::initialization_input(7)?,
    )?;
    let parameters = crate::engine::dump_state(&engine)?.bytes().to_vec();
    Ok((configuration, engine, parameters))
}

#[test]
fn should_execute_all_actual_products_when_the_authenticated_burn_sequence_is_prepared()
-> Result<(), Box<dyn Error>> {
    // Given: one real CPU parameter generation, two discriminating inputs and authenticated files.
    let directory = super::super::when_ordinary_boundary_is_admitted_tests::Fixture::new()?;
    let (configuration, engine, parameters) = bf16_cpu_parameters_fixture()?;
    let shape = TensorShape::new(&[2, 2])?;
    let batches = [[0.25, -0.5, 0.75, 1.0], [-0.5, 0.75, 1.0, -0.25]];
    let mut independent = BurnResidentPredictionOwner::new(engine)?;
    let first = independent.predict(&shape, &batches[0], "independent-first")?;
    let second = independent.predict(&shape, &batches[1], "independent-second")?;
    let bits = |output: &BurnGraphForwardResult| {
        output
            .output_values()
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>()
    };
    let mut payloads = vec![("parameters", parameters)];
    for (role, values) in ["step_00000000_input", "step_00000001_input"]
        .into_iter()
        .zip(batches)
    {
        payloads.push((
            role,
            encode_tensorpack(vec![TensorRecord::new(
                TensorName::parse("input")?,
                ElementDataType::Binary32,
                vec![2, 2],
                values.into_iter().flat_map(f32::to_le_bytes).collect(),
            )?])?,
        ));
    }
    payloads.push((
        forward_sequence::CONTROL_ROLE,
        br#"{"forward_count":4,"schema":"kamerton.forward-sequence-control/v1"}"#.to_vec(),
    ));
    let (request, authenticated) = authenticated_request(&directory.0, &configuration, &payloads)?;
    EXECUTION_WITNESSES.with(|witnesses| witnesses.borrow_mut().clear());
    // When: the actual production sequence composition loads once and executes N=4 forwards.
    let (products, _provenance) = prepare(&request, &authenticated, &configuration, None)
        .map_err(|(code, reason)| format!("sequence exit {code}: {reason}"))?;
    // Then: inputs discriminate, all N*(2+3B) real products completed, and only the last is published.
    assert_ne!(bits(&first), bits(&second));
    let products_observed = EXECUTION_WITNESSES.with(|witnesses| {
        witnesses
            .borrow()
            .iter()
            .map(|witness| witness())
            .collect::<Vec<_>>()
    });
    let blocks = u64::try_from(configuration.model_configuration().block_count())?;
    assert_eq!(products_observed, [4 * (2 + 3 * blocks)]);
    let expected = graph::encode(
        "output",
        second.activation_data_type(),
        second.output_shape().dimensions(),
        graph::stored_payload(second.output_values(), second.activation_data_type()),
    )
    .map_err(|(code, reason)| format!("output exit {code}: {reason}"))?;
    assert_eq!(
        products,
        [kamerton_runner_support::PublishedMember::new(
            "output", expected
        )]
    );
    Ok(())
}

fn authenticated_request(
    directory: &std::path::Path,
    configuration: &AdmittedConfiguration,
    payloads: &[(&str, Vec<u8>)],
) -> Result<(EngineRequest, AuthenticatedInputs), Box<dyn Error>> {
    let mut inputs = Vec::new();
    for (role, bytes) in payloads {
        std::fs::write(directory.join(role), bytes)?;
        inputs.push(input_reference(role, bytes));
    }
    let request = EngineRequest::new(EngineRequestValues {
        contract_id: kamerton_contracts::v1::ENGINE_PROTOCOL_CONTRACT_ID.into(),
        request_id: "actual-burn-sequence".into(),
        verb: "forward".into(),
        output_directory: "out".into(),
        requested_execution: configuration
            .execution_configuration()
            .to_protocol_execution(),
        allow_substitution: false,
        configuration: parse_json(&configuration.serialize()?)?,
        inputs: inputs.into(),
        expected_outputs: vec![OutputDeclaration::new(
            "output".into(),
            kamerton_tensorpack::CONTRACT_ID.into(),
            kamerton_tensorpack::MEDIA_TYPE.into(),
            "out/output.tpk".into(),
        )]
        .into(),
    });
    let names = payloads.iter().map(|(name, _)| *name).collect::<Vec<_>>();
    let authenticated = kamerton_runner_support::authenticate_inputs(
        &directory.join("request.json"),
        &request,
        &names,
    )
    .map_err(|_| "sequence fixture input authentication failed")?;
    Ok((request, authenticated))
}

fn input_reference(role: &str, bytes: &[u8]) -> ArtifactReference {
    let protocol = role == forward_sequence::CONTROL_ROLE;
    let (contract, media) = if protocol {
        (
            kamerton_contracts::v1::ENGINE_PROTOCOL_CONTRACT_ID,
            "application/json",
        )
    } else {
        (
            kamerton_tensorpack::CONTRACT_ID,
            kamerton_tensorpack::MEDIA_TYPE,
        )
    };
    ArtifactReference::new(
        role.into(),
        contract.into(),
        media.into(),
        role.into(),
        bytes.len().to_string().into(),
        sha256_hex(bytes).into(),
    )
}
