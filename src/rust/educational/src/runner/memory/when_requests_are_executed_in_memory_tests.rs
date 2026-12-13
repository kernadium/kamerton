//! The in-memory entry returns the process route's exact bytes and refusal classes.

use super::memory_request_test_support::{
    INIT_OUTPUTS, SEED, TinyRequest, bytes_of, contents, input_pack, names, target_pack,
};
use kamerton_contracts::v1::ENGINE_PROTOCOL_CONTRACT_ID;
use rstest::rstest;
use std::error::Error;

#[rstest]
#[case::fp32("fp32")]
#[case::bf16("bf16")]
fn should_return_process_route_bytes_when_init_and_forward_execute_in_memory(
    #[case] dtype: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: one tiny init request and its seed, held in memory and in a request directory.
    let init = TinyRequest::new(
        dtype,
        "init",
        (true, false),
        &[("initialization_input", SEED)],
    )
    .expecting(&INIT_OUTPUTS);

    // When: both routes execute init, then forward on the in-memory initial parameters.
    let memory_init = init.execute_in_memory()?;
    let process_init = init.run_process()?;
    let parameters = bytes_of(&memory_init, "initial_parameters")?;
    let (input, target) = (input_pack(0.25)?, target_pack()?);
    let forward = TinyRequest::new(
        dtype,
        "forward",
        (false, true),
        &[
            ("parameters", parameters),
            ("input", &input),
            ("target", &target),
        ],
    )
    .expecting(&["output", "loss"]);
    let memory_forward = forward.execute_in_memory()?;
    let process_forward = forward.run_process()?;

    // Then: every declared output is byte-identical and returned in declaration order.
    assert_eq!(contents(&memory_init), process_init);
    assert_eq!(contents(&memory_forward), process_forward);
    assert_eq!(names(&memory_init), INIT_OUTPUTS);
    assert_eq!(names(&memory_forward), ["output", "loss"]);
    Ok(())
}

#[rstest]
#[case::unparsable_request("unparsable_request")]
#[case::changed_seed("changed_seed")]
#[case::noncanonical_seed("noncanonical_seed")]
#[case::workload_at_init("workload_at_init")]
#[case::non_finite_input("non_finite_input")]
fn should_refuse_with_the_process_exit_code_when_a_request_cannot_execute(
    #[case] defect: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: one tiny request carrying exactly one adjacent defect.
    let mut request = match defect {
        "unparsable_request" | "changed_seed" => TinyRequest::new(
            "fp32",
            "init",
            (true, false),
            &[("initialization_input", SEED)],
        ),
        "noncanonical_seed" => TinyRequest::new(
            "fp32",
            "init",
            (true, false),
            &[("initialization_input", &[SEED, b"\n"].concat())],
        ),
        "workload_at_init" => TinyRequest::new(
            "fp32",
            "init",
            (true, true),
            &[("initialization_input", SEED)],
        ),
        "non_finite_input" => {
            let parameters = TinyRequest::new("fp32", "init", (false, false), &[])
                .seeded()
                .expecting(&INIT_OUTPUTS[..2])
                .execute_in_memory()?;
            let input = input_pack(f32::NAN)?;
            TinyRequest::new(
                "fp32",
                "forward",
                (false, true),
                &[
                    ("parameters", bytes_of(&parameters, "initial_parameters")?),
                    ("input", &input),
                    ("target", &target_pack()?),
                ],
            )
        }
        other => return Err(format!("unknown defect {other}").into()),
    };
    let outputs: &[&str] = if request.verb == "init" {
        &INIT_OUTPUTS
    } else {
        &["output", "loss"]
    };
    request = request.expecting(outputs);
    if defect == "unparsable_request" {
        request.bytes = b"{\"contract_id\":".to_vec();
    }
    if defect == "changed_seed" {
        request.inputs[0].1 = br#"{"parameter_seed":"0x0000000000000124"}"#.to_vec();
    }

    // When: the process route and the in-memory route each receive the same bytes.
    let process_code = request.process_exit_code()?;
    let memory = request.execute_in_memory();

    // Then: the in-memory refusal carries the process exit code and returns no output.
    let refusal = memory
        .err()
        .ok_or("in-memory request unexpectedly succeeded")?;
    assert_ne!(process_code, 0, "{defect}");
    assert_eq!(refusal.exit_code(), i32::from(process_code), "{defect}");
    assert!(!refusal.message().is_empty());
    Ok(())
}

#[test]
fn should_refuse_as_failed_when_the_in_memory_entry_does_not_offer_the_verb()
-> Result<(), Box<dyn Error>> {
    // Given: an admissible capabilities request, a verb outside the offered init, forward,
    // backward and train-step.
    let mut request = TinyRequest::new("fp32", "capabilities", (false, false), &[]);
    request.configuration = "{}".to_owned();
    request.outputs = vec![(
        "capability_evidence".to_owned(),
        ENGINE_PROTOCOL_CONTRACT_ID,
        "application/json",
    )];

    // When: the in-memory entry admits and dispatches it.
    let observed = request.execute_in_memory();

    // Then: it refuses as a reached failure with no output.
    let refusal = observed
        .err()
        .ok_or("in-memory entry executed a verb it does not offer")?;
    assert_eq!(refusal.exit_code(), 1);
    assert_eq!(
        refusal.message(),
        "capabilities is not offered by the in-memory entry"
    );
    Ok(())
}
