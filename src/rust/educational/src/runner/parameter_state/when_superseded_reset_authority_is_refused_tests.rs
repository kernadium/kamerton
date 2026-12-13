//! Real sequential native resets supply well-formed current and superseded authority events.

use super::super::artifact_authentication::authenticate_inputs;
use super::super::operation_error::OperationFailureClass;
use super::super::optimizer::native_optimizer_test_support::{SnapshotFixture, snapshot};
use super::super::publication::artifact_publication_typed_test_support::TestDirectory;
use super::super::reset::native_reset::{PreparedReset, ResetAction, ResetResult};
use super::super::snapshot::snapshot_json::{array, object};
use crate::configuration::{OptimizerVariant, ParameterShapePlan};
use crate::kernels::EducationalExecutionProfile;
use crate::optimizer;
use kamerton_contracts::v1::{ArtifactReference, EngineRequest, ProtocolJsonValue};
use kamerton_cryptography::sha256_hex;
use rstest::rstest;
use std::{error::Error, fs};

#[rstest]
#[case::fp32(false)]
#[case::bf16(true)]
fn should_refuse_superseded_event_after_a_second_real_reset_of_the_same_coordinate(
    #[case] bf16: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: two actual native resets advance one coordinate from generation zero to two.
    let mut fixture = super::super::training::when_train_step_is_composed_tests::loaded(
        OptimizerVariant::AdamW32,
        bf16,
    )?;
    let first = reset(&mut fixture, 'a')?;
    let second = reset(&mut fixture, 'b')?;
    let first_event = member(&first, "neuron_reset_event")?;
    let second_event = member(&second, "neuron_reset_event")?;
    let plan = ParameterShapePlan::new(fixture.configuration.model_configuration());
    let earlier = decode(&plan, first_event)?;
    let current = decode(&plan, second_event)?;
    assert_eq!(
        earlier.post_parameter_generation_id(),
        current.pre_parameter_generation_id()
    );
    assert_eq!(
        earlier.post_generation_ledger_sha256(),
        current.pre_generation_ledger_sha256()
    );
    assert_ne!(
        earlier.post_generation_ledger_sha256(),
        current.post_generation_ledger_sha256()
    );
    let provenance = object(vec![
        ("update_evidence", ProtocolJsonValue::Null),
        ("train_steps", array([])),
        ("snapshots", array([])),
    ]);
    // When: both events authenticate against their exact bytes and an explicitly rebound output identity.
    for (event, stale) in [(second_event, false), (first_event, true)] {
        let directory = TestDirectory::new()?;
        fs::write(directory.path().join("event.json"), event)?;
        let supplied = reference("last_reset_event", event);
        let mut values = super::super::protocol::dispatch_test_support::valid_request_values(
            "backward",
            EducationalExecutionProfile::Binary32Diagnostic,
        );
        values.inputs = vec![supplied].into_boxed_slice();
        let request = EngineRequest::new(values);
        let authenticated = authenticate_inputs(
            &directory.path().join("request.json"),
            &request,
            &["last_reset_event"],
        )
        .map_err(|_| "event authentication")?;
        let outputs = [
            reference("neuron_reset_event", event),
            reference(
                "next_neuron_reset_ledger",
                member(&second, "next_neuron_reset_ledger")?,
            ),
        ];
        let result = super::reset_generation(
            &request,
            &authenticated,
            &fixture.configuration,
            &provenance,
            &outputs,
        );
        // Then: current authority succeeds while superseded, well-formed authority is a usage refusal.
        if stale {
            let failure = result
                .err()
                .ok_or("superseded event adopted current parameters")?;
            assert!(matches!(failure.class, OperationFailureClass::Usage));
            assert_eq!(
                failure.message,
                "reset producer post-ledger identity differs"
            );
        } else {
            assert_eq!(result?, current.post_parameter_generation_id());
        }
    }
    Ok(())
}

fn decode(
    plan: &ParameterShapePlan,
    bytes: &[u8],
) -> Result<optimizer::OptimizerResetEvent, Box<dyn Error>> {
    Ok(optimizer::decode_reset_event(
        plan,
        bytes,
        &optimizer::PayloadIdentity::from_bytes(bytes)?,
    )?)
}

fn reset(fixture: &mut SnapshotFixture, action: char) -> Result<ResetResult, Box<dyn Error>> {
    let before = snapshot(fixture)?;
    let prepared = PreparedReset::prepare(
        &fixture.engine,
        &fixture.optimizer,
        &fixture.initialization_record,
        &fixture.configuration,
        ResetAction {
            coordinates: &[optimizer::OptimizerResetCoordinate::new(0, 0)],
            ledger: before.1.neuron_reset_generation_ledger_bytes(),
            request_sha256: &action.to_string().repeat(64),
        },
    )?;
    Ok(prepared.adopt(&mut fixture.engine, &mut fixture.optimizer)?)
}

fn member<'a>(result: &'a ResetResult, role: &str) -> Result<&'a [u8], Box<dyn Error>> {
    result
        .members
        .iter()
        .find(|(name, _)| *name == role)
        .map(|(_, bytes)| bytes.as_slice())
        .ok_or_else(|| "reset member".into())
}

fn reference(role: &str, bytes: &[u8]) -> ArtifactReference {
    ArtifactReference::new(
        role.into(),
        "kamerton:engine_protocol:1.0".into(),
        "application/json".into(),
        "event.json".into(),
        bytes.len().to_string().into(),
        sha256_hex(bytes).into(),
    )
}
