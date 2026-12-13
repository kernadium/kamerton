//! Closed ordinary backward request admission and diagnostic-capture pairing rules.

use std::error::Error;

use super::backward_request::admit;
use super::parse_request;
use super::request_test_support::{
    PROTOCOL, RequestFixture, SINGLE_BLOCK_MODEL, TENSORPACK, WORKLOAD, build_request,
};

fn backward_json(
    workload: &str,
    inputs: &[(&str, (&str, &str))],
    outputs: &[(&str, (&str, &str))],
) -> String {
    build_request(
        RequestFixture {
            verb: "backward",
            request_id: "backward-1",
            model: SINGLE_BLOCK_MODEL,
            optimizer: "null",
            workload,
        },
        inputs,
        outputs,
    )
}

fn mandatory_inputs() -> Vec<(&'static str, (&'static str, &'static str))> {
    vec![
        ("parameters", TENSORPACK),
        ("input", TENSORPACK),
        ("target", TENSORPACK),
    ]
}

fn mandatory_outputs() -> Vec<(&'static str, (&'static str, &'static str))> {
    vec![
        ("backward_output", TENSORPACK),
        ("gradient_snapshot", TENSORPACK),
    ]
}

#[test]
fn should_admit_closed_backward_shapes_with_optional_lineage_and_paired_capture()
-> Result<(), Box<dyn Error>> {
    // Given: minimal backward, lineage-joined backward, and paired diagnostic-capture requests.
    let minimal = parse_request(
        backward_json(WORKLOAD, &mandatory_inputs(), &mandatory_outputs()).as_bytes(),
    )?;
    let mut with_lineage_inputs = mandatory_inputs();
    with_lineage_inputs.push(("parameter_state_report", PROTOCOL));
    with_lineage_inputs.push(("last_reset_event", PROTOCOL));
    let with_lineage = parse_request(
        backward_json(WORKLOAD, &with_lineage_inputs, &mandatory_outputs()).as_bytes(),
    )?;
    let mut with_capture_inputs = mandatory_inputs();
    with_capture_inputs.push(("diagnostic_capture_selection", PROTOCOL));
    let mut with_capture_outputs = mandatory_outputs();
    with_capture_outputs.push(("diagnostic_capture", TENSORPACK));
    let with_capture = parse_request(
        backward_json(WORKLOAD, &with_capture_inputs, &with_capture_outputs).as_bytes(),
    )?;
    // When: admit each closed ordinary backward request envelope.
    let minimal_admitted = admit(&minimal)?;
    let lineage_admitted = admit(&with_lineage)?;
    let capture_admitted = admit(&with_capture)?;
    // Then: ordinary and lineage requests serve cleanly while paired capture reports unserved_role.
    assert_eq!(minimal_admitted.unserved_role, None);
    assert_eq!(lineage_admitted.unserved_role, None);
    assert_eq!(capture_admitted.unserved_role, Some("diagnostic_capture"));
    Ok(())
}

#[test]
fn should_refuse_missing_workload_loss_or_mandatory_backward_roles() -> Result<(), Box<dyn Error>> {
    // Given: backward requests missing workload, loss, or each mandatory input/output role.
    let no_loss = r#"{"batch_size":1,"loss_identity":null}"#;
    let mut bad_cases = vec![
        (
            backward_json("null", &mandatory_inputs(), &mandatory_outputs()),
            "backward requires a nonnull workload and loss",
        ),
        (
            backward_json(no_loss, &mandatory_inputs(), &mandatory_outputs()),
            "backward requires a nonnull workload and loss",
        ),
    ];
    for omit in ["parameters", "input", "target"] {
        let inputs: Vec<_> = mandatory_inputs()
            .into_iter()
            .filter(|(role, _)| *role != omit)
            .collect();
        bad_cases.push((
            backward_json(WORKLOAD, &inputs, &mandatory_outputs()),
            "mandatory backward input absent",
        ));
    }
    for omit in ["backward_output", "gradient_snapshot"] {
        let outputs: Vec<_> = mandatory_outputs()
            .into_iter()
            .filter(|(role, _)| *role != omit)
            .collect();
        bad_cases.push((
            backward_json(WORKLOAD, &mandatory_inputs(), &outputs),
            "mandatory backward output absent",
        ));
    }
    // When: each incomplete backward request is validated before runtime work.
    let outcomes: Vec<_> = bad_cases
        .iter()
        .map(|(text, expected)| {
            parse_request(text.as_bytes()).map(|req| (admit(&req).err(), Some(*expected)))
        })
        .collect::<Result<_, _>>()?;
    // Then: every missing workload, loss, input, or output fails with its exact refusal reason.
    for (observed, expected) in outcomes {
        assert_eq!(observed, expected);
    }
    Ok(())
}

#[test]
fn should_refuse_unknown_roles_wrong_contracts_orphan_reset_and_unpaired_capture()
-> Result<(), Box<dyn Error>> {
    // Given: requests with foreign roles, wrong media types, orphan reset event, or half-paired capture.
    let mut unknown_in = mandatory_inputs();
    unknown_in.push(("activation_cache", TENSORPACK));
    let mut wrong_in_contract = mandatory_inputs();
    wrong_in_contract[0] = ("parameters", PROTOCOL);
    let mut orphan_reset = mandatory_inputs();
    orphan_reset.push(("last_reset_event", PROTOCOL));
    let mut select_only = mandatory_inputs();
    select_only.push(("diagnostic_capture_selection", PROTOCOL));
    let mut unknown_out = mandatory_outputs();
    unknown_out.push(("output", TENSORPACK));
    let mut wrong_out_contract = mandatory_outputs();
    wrong_out_contract[0] = ("backward_output", PROTOCOL);
    let mut capture_only = mandatory_outputs();
    capture_only.push(("diagnostic_capture", TENSORPACK));
    let cases = [
        (
            backward_json(WORKLOAD, &unknown_in, &mandatory_outputs()),
            "unknown backward input role",
        ),
        (
            backward_json(WORKLOAD, &wrong_in_contract, &mandatory_outputs()),
            "backward input contract or media type differs",
        ),
        (
            backward_json(WORKLOAD, &orphan_reset, &mandatory_outputs()),
            "backward reset event requires its producer report",
        ),
        (
            backward_json(WORKLOAD, &select_only, &mandatory_outputs()),
            "diagnostic selection and output must be paired",
        ),
        (
            backward_json(WORKLOAD, &mandatory_inputs(), &unknown_out),
            "unknown backward output role",
        ),
        (
            backward_json(WORKLOAD, &mandatory_inputs(), &wrong_out_contract),
            "backward output contract or media type differs",
        ),
        (
            backward_json(WORKLOAD, &mandatory_inputs(), &capture_only),
            "diagnostic selection and output must be paired",
        ),
    ];
    // When: admit checks role closures, contracts, reset-event pairing, and capture pairing.
    let outcomes: Vec<_> = cases
        .iter()
        .map(|(text, expected)| {
            parse_request(text.as_bytes()).map(|req| (admit(&req).err(), Some(*expected)))
        })
        .collect::<Result<_, _>>()?;
    // Then: every malformed role or pairing combination fails with its exact refusal reason.
    for (observed, expected) in outcomes {
        assert_eq!(observed, expected);
    }
    Ok(())
}
