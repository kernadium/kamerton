//! A single forward's declared roles are admitted before any input is read; these tests bind no
//! device, and every declared input names a file that does not exist.

use super::*;
use crate::runner::process::{operation_failure::OperationFailureClass, request_test_support};
use std::error::Error;

/// One single-forward declaration and the refusal it earns: `None` when its roles agree, otherwise
/// a fragment of the usage message that names the contradiction.
struct RoleCase {
    case_id: &'static str,
    inputs: &'static [&'static str],
    outputs: &'static [&'static str],
    loss: bool,
    refusal: Option<&'static str>,
}

const PAIRING_REFUSAL: &str = "target, loss output and configured loss must be present together";

const ROLE_CASES: [RoleCase; 6] = [
    RoleCase {
        case_id: "paired_loss",
        inputs: &["parameters", "input", "target"],
        outputs: &["output", "loss"],
        loss: true,
        refusal: None,
    },
    RoleCase {
        case_id: "prediction_only",
        inputs: &["parameters", "input"],
        outputs: &["output"],
        loss: false,
        refusal: None,
    },
    RoleCase {
        case_id: "missing_target",
        inputs: &["parameters", "input"],
        outputs: &["output", "loss"],
        loss: true,
        refusal: Some(PAIRING_REFUSAL),
    },
    RoleCase {
        case_id: "missing_loss_output",
        inputs: &["parameters", "input", "target"],
        outputs: &["output"],
        loss: true,
        refusal: Some(PAIRING_REFUSAL),
    },
    RoleCase {
        case_id: "unconfigured_loss",
        inputs: &["parameters", "input", "target"],
        outputs: &["output", "loss"],
        loss: false,
        refusal: Some(PAIRING_REFUSAL),
    },
    RoleCase {
        case_id: "unknown_role",
        inputs: &["parameters", "input", "unknown"],
        outputs: &["output"],
        loss: false,
        refusal: Some("unknown forward input role"),
    },
];

#[test]
fn should_refuse_as_usage_before_input_capture_when_single_forward_roles_contradict()
-> Result<(), Box<dyn Error>> {
    for case in &ROLE_CASES {
        // Given: one single forward whose declared input files are all missing.
        let request =
            request_test_support::forward_request(case.inputs, case.outputs, case.loss, &[])?;

        // When: the engine's forward preflight runs, before the shared input capture.
        let observed = preflight(&request);

        // Then: agreeing roles pass without reading a file. A contradiction is a usage refusal
        // that names it, where the shared capture could only report a failed input.
        match (observed, case.refusal) {
            (Ok(()), None) => {}
            (Err(failure), Some(reason)) => {
                assert_eq!(
                    failure.class,
                    OperationFailureClass::Usage,
                    "{}",
                    case.case_id
                );
                assert!(failure.message.contains(reason), "{}", case.case_id);
                let capture =
                    kamerton_host_runner::request_roles::forward_request::capture_policy(&request);
                assert!(capture.is_err(), "{}", case.case_id);
            }
            (observed, _) => {
                return Err(format!("{}: unexpected {observed:?}", case.case_id).into());
            }
        }
    }
    Ok(())
}
