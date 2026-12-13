//! Real rust_cubecl sequence admission and pre-I/O refusal; these tests bind no device.

use super::*;
use crate::runner::process::{
    DispatchRoute, RequestDispatchError,
    forward_request::{self, ForwardAdmission},
    request_semantics, request_test_support,
};
use kamerton_host_runner::request_roles::train_sequence::TrainAdmissionSurface;
use std::error::Error;

#[test]
fn should_admit_two_distinct_inputs_and_only_the_final_prediction() -> Result<(), Box<dyn Error>> {
    // Given: complete weight authority and K=2, with no target/loss/backward outputs.
    let request = request(&["step_00000000_input", "step_00000001_input"], false)?;
    // When: the actual engine-owned ordinary-forward admission selects a lifetime.
    let ForwardAdmission::Sequence(configuration) = forward_request::admit(&request)? else {
        return Err("single forward selected".into());
    };
    // Then: its weights-only configuration and ordered source identities remain exact.
    assert!(configuration.optimizer_configuration().is_none());
    assert_eq!(forward_sequence::sources(&request)?.len(), 2);
    assert!(
        request_semantics::validate_for_surface(
            &request,
            DispatchRoute::Forward,
            TrainAdmissionSurface::OneShot,
        )
        .is_ok()
    );
    Ok(())
}

#[rstest::rstest]
#[case::missing_input(vec![], false)]
#[case::gap(vec!["step_00000001_input"], false)]
#[case::target_mix(vec!["step_00000000_input", "target"], false)]
#[case::malformed(vec!["step_0000000_input"], false)]
#[case::loss(vec!["step_00000000_input"], true)]
fn should_refuse_invalid_sequences_at_the_real_pre_io_dispatch_boundary(
    #[case] roles: Vec<&str>,
    #[case] loss: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: missing files and one independent malformed sequence declaration.
    let request = request(&roles, loss)?;
    // When: the production semantic dispatch runs before input authentication.
    let observed = request_semantics::validate_for_surface(
        &request,
        DispatchRoute::Forward,
        TrainAdmissionSurface::OneShot,
    );
    // Then: the engine reports its ordinary sequence usage error without querying a device.
    assert!(matches!(
        observed,
        Err(RequestDispatchError::InvalidForwardRequest(_))
    ));
    Ok(())
}

#[rstest::rstest]
#[case::valid(
    br#"{"forward_count":4,"schema":"kamerton.forward-sequence-control/v1"}"#,
    true
)]
#[case::count_below_inputs(
    br#"{"forward_count":1,"schema":"kamerton.forward-sequence-control/v1"}"#,
    false
)]
#[case::count_above_bound(
    br#"{"forward_count":4097,"schema":"kamerton.forward-sequence-control/v1"}"#,
    false
)]
#[case::foreign_schema(br#"{"forward_count":4,"schema":"foreign"}"#, false)]
#[case::noncanonical(
    br#"{ "forward_count":4,"schema":"kamerton.forward-sequence-control/v1"}"#,
    false
)]
fn should_admit_only_valid_control_when_numerical_sources_are_absent(
    #[case] control: &[u8],
    #[case] admitted: bool,
) -> Result<(), Box<dyn Error>> {
    use crate::runner::process::operation_failure::OperationFailureClass;
    // Given: real authenticated control, absent weights/tensors and no bound device.
    let request = controlled_request(
        &["step_00000000_input", "step_00000001_input"],
        false,
        control,
    )?;
    let root = std::env::temp_dir().join(format!(
        "kamerton-cubecl-resident-control-{}-{}",
        std::process::id(),
        kamerton_cryptography::sha256_hex(control)
    ));
    std::fs::create_dir_all(&root)?;
    std::fs::write(root.join("missing-1"), control)?;
    let invocation = kamerton_runner_support::RunnerInvocation::parse(
        [
            "forward".into(),
            "--request".into(),
            root.join("request.json").into_os_string(),
            "--report".into(),
            root.join("out/report.json").into_os_string(),
        ],
        kamerton_runner_support::is_ordinary_verb,
    )
    .map_err(|_| "closed forward invocation refused")?;
    // When: the same preflight used by executable dispatch reads work control first.
    let observed = preflight(&invocation, &request);
    // Then: valid control alone succeeds; all invalid forms are usage before missing model I/O.
    assert!(match observed {
        Ok(()) => admitted,
        Err(failure) => !admitted && failure.class == OperationFailureClass::Usage,
    });
    Ok(())
}

fn request(roles: &[&str], loss: bool) -> Result<EngineRequest, Box<dyn Error>> {
    controlled_request(
        roles,
        loss,
        br#"{"forward_count":4,"schema":"kamerton.forward-sequence-control/v1"}"#,
    )
}

/// A sequence request: the parameters, the work control, then `roles`, with one prediction output.
fn controlled_request(
    roles: &[&str],
    loss: bool,
    control: &[u8],
) -> Result<EngineRequest, Box<dyn Error>> {
    let mut inputs = vec!["parameters", forward_sequence::CONTROL_ROLE];
    inputs.extend(roles);
    request_test_support::forward_request(&inputs, &["output"], loss, control)
}
