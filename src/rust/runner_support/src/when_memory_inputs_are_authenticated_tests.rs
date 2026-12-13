//! Behavioral tests for authenticating declared inputs from caller-supplied memory.

use std::error::Error;

use kamerton_contracts::v1::EngineRequest;
use kamerton_cryptography::sha256_hex;
use rstest::rstest;

use super::{authenticate_memory_inputs, parse_request};

const PARAMETERS: &[u8] = b"parameter bytes";
const INPUT: &[u8] = b"input bytes";
const ORIGINAL_CAPTURE_LIMIT: usize = 16 * 1024 * 1024;

#[test]
fn should_keep_single_control_bounded_when_parameter_policy_permits_a_larger_binary()
-> Result<(), Box<dyn Error>> {
    // Given: synthetic transport bytes above the old bound, not numerical or engine evidence.
    let bytes = vec![0; ORIGINAL_CAPTURE_LIMIT + 1];
    let request = request_declaring(&[("parameters", &bytes)])?;
    let policy = super::InputCapturePolicy::forward_parameters(&request, bytes.len() as u64)
        .map_err(|_| "explicit transport fixture allowance refused")?;
    // When: memory parameter capture uses its explicit per-request policy.
    let captured = super::authenticate_memory_inputs_with_policy(
        &request,
        &[("parameters", &bytes)],
        &["parameters"],
        &policy,
    )
    .map_err(|_| "bounded transport capture refused")?;
    // Then: unrelated single controls and the default session wrapper still cannot borrow it.
    assert_eq!(captured.bytes("parameters"), Some(bytes.as_slice()));
    assert!(super::authenticate_memory_input(&request.inputs()[0], &bytes).is_err());
    assert!(
        super::memory::session_inputs(&request, &[("parameters", &bytes)], &["parameters"])
            .is_err()
    );
    Ok(())
}

#[test]
fn should_capture_a_tensor_above_the_old_bound_when_its_shape_allowance_covers_it()
-> Result<(), Box<dyn Error>> {
    // Given: a synthetic input just above 16 MiB and an allowance equal to its declared extent.
    let input = vec![0; ORIGINAL_CAPTURE_LIMIT + 64];
    let request = request_declaring(&[("parameters", PARAMETERS), ("input", input.as_slice())])?;
    let policy = super::InputCapturePolicy::forward_configuration(&request)
        .and_then(|policy| policy.with_forward_tensor(&request, "input", input.len() as u64))
        .map_err(|_| "explicit tensor allowance refused")?;
    // When: both roles are captured under that per-request policy.
    let captured = super::authenticate_memory_inputs_with_policy(
        &request,
        &[("parameters", PARAMETERS), ("input", input.as_slice())],
        &["parameters", "input"],
        &policy,
    )
    .map_err(|_| "allowed tensor capture refused")?;
    // Then: the allowed role holds its exact bytes and the default law still refuses it.
    assert_eq!(captured.bytes("input"), Some(input.as_slice()));
    assert!(
        authenticate_memory_inputs(
            &request,
            &[("parameters", PARAMETERS), ("input", input.as_slice())],
            &["input"]
        )
        .is_err()
    );
    Ok(())
}

#[rstest]
#[case::beyond_allowance("beyond")]
#[case::tampered_byte("tampered")]
#[case::allowance_for_another_role("other_role")]
#[case::repeated_allowance("repeated")]
#[case::unbound_policy("unbound")]
fn should_refuse_a_large_tensor_when_its_allowance_or_bytes_differ(
    #[case] fault: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: a declared input just above 16 MiB and one adjacent allowance or byte defect.
    let input = vec![0; ORIGINAL_CAPTURE_LIMIT + 64];
    let mut tampered = input.clone();
    tampered[ORIGINAL_CAPTURE_LIMIT] ^= 1;
    let request = request_declaring(&[("parameters", PARAMETERS), ("input", input.as_slice())])?;
    let declared = input.len() as u64;
    let bound = if fault == "unbound" {
        Ok(super::InputCapturePolicy::default())
    } else {
        super::InputCapturePolicy::forward_configuration(&request)
    };
    let policy = bound.and_then(|policy| match fault {
        "beyond" => policy.with_forward_tensor(&request, "input", declared - 1),
        "other_role" => policy.with_forward_tensor(&request, "parameters", declared),
        "repeated" => policy
            .with_forward_tensor(&request, "input", declared)?
            .with_forward_tensor(&request, "input", declared),
        _ => policy.with_forward_tensor(&request, "input", declared),
    });
    let supplied = if fault == "tampered" {
        tampered.as_slice()
    } else {
        input.as_slice()
    };
    // When: the policy is admitted, if at all, and the input is captured under it.
    let captured = policy.and_then(|policy| {
        super::authenticate_memory_inputs_with_policy(
            &request,
            &[("parameters", PARAMETERS), ("input", supplied)],
            &["input"],
            &policy,
        )
    });
    // Then: no over-extent allowance, changed byte or borrowed allowance is accepted.
    assert!(captured.is_err(), "{fault}");
    Ok(())
}

#[test]
fn should_capture_only_requested_roles_when_supplied_bytes_match_declarations()
-> Result<(), Box<dyn Error>> {
    // Given: a request declaring two inputs and exactly matching supplied bytes for both.
    let request = request_declaring(&[("parameters", PARAMETERS), ("input", INPUT)])?;
    let supplied: [(&str, &[u8]); 2] = [("input", INPUT), ("parameters", PARAMETERS)];

    // When: only the input role is captured.
    let authenticated = authenticate_memory_inputs(&request, &supplied, &["input"])
        .map_err(|_| "matching memory inputs were refused")?;

    // Then: the captured role returns its exact bytes and the uncaptured role is not retained.
    assert_eq!(authenticated.bytes("input"), Some(INPUT));
    assert_eq!(authenticated.bytes("parameters"), None);
    let session = super::memory::session_inputs(&request, &supplied, &["input"])?;
    assert_eq!(session.bytes("input"), Some(INPUT));
    Ok(())
}

#[rstest]
#[case::changed_digest("changed_digest")]
#[case::extended_extent("extended_extent")]
#[case::missing_role("missing_role")]
#[case::repeated_role("repeated_role")]
#[case::undeclared_role("undeclared_role")]
#[case::undeclared_capture("undeclared_capture")]
fn should_refuse_supplied_inputs_when_they_differ_from_declarations(
    #[case] mutation: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: a two-input request and one adjacent defect in the supplied set or capture list.
    let request = request_declaring(&[("parameters", PARAMETERS), ("input", INPUT)])?;
    let changed = b"INPUT bytes";
    let extended = b"input bytes!";
    let (supplied, capture): (Vec<(&str, &[u8])>, &[&str]) = match mutation {
        "changed_digest" => (
            vec![("parameters", PARAMETERS), ("input", changed)],
            &["input"],
        ),
        "extended_extent" => (
            vec![("parameters", PARAMETERS), ("input", extended)],
            &["input"],
        ),
        "missing_role" => (vec![("parameters", PARAMETERS)], &["parameters"]),
        "repeated_role" => (
            vec![("parameters", PARAMETERS), ("parameters", PARAMETERS)],
            &["parameters"],
        ),
        "undeclared_role" => (
            vec![
                ("parameters", PARAMETERS),
                ("input", INPUT),
                ("target", INPUT),
            ],
            &["input"],
        ),
        "undeclared_capture" => (
            vec![("parameters", PARAMETERS), ("input", INPUT)],
            &["target"],
        ),
        other => return Err(format!("unknown mutation {other}").into()),
    };

    // When: the memory route authenticates the supplied set.
    let observed = authenticate_memory_inputs(&request, &supplied, capture);

    // Then: nothing is admitted.
    assert!(observed.is_err(), "{mutation}");
    assert_eq!(
        super::memory::session_inputs(&request, &supplied, capture)
            .err()
            .ok_or("session inputs must also refuse")?
            .exit_code(),
        4
    );
    Ok(())
}

#[test]
fn should_deliver_a_decoded_session_request_to_the_engine_owned_admission()
-> Result<(), Box<dyn Error>> {
    // Given: a valid request envelope containing one authenticated input.
    let request = request_bytes(&[("input", INPUT)]);
    let envelope = super::memory_envelope::encode_request(request.as_bytes(), &[("input", INPUT)])?;

    // When: the engine callback selects the captured role after decoding.
    let observed = super::memory::session_request(&envelope, |request, supplied| {
        super::memory::session_inputs(request, supplied, &["input"])
    })?;

    // Then: the callback received the request and its exact supplied bytes.
    assert_eq!(observed.bytes("input"), Some(INPUT));
    Ok(())
}

#[rstest]
#[case::malformed_envelope(false)]
#[case::malformed_request(true)]
fn should_refuse_invalid_session_bytes_before_calling_engine_admission(
    #[case] wrap_request: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: either an invalid envelope or an envelope containing invalid request JSON.
    let bytes = if wrap_request {
        super::memory_envelope::encode_request(b"invalid", &[])?
    } else {
        b"invalid".to_vec()
    };
    let mut called = false;

    // When: the session decoder receives those bytes.
    let result = super::memory::session_request(&bytes, |_, _| {
        called = true;
        Ok(())
    });

    // Then: it preserves the ordinary format refusal without entering engine code.
    assert!(matches!(result, Err(refusal) if refusal.exit_code() == 4));
    assert!(!called);
    Ok(())
}

fn request_declaring(inputs: &[(&str, &[u8])]) -> Result<EngineRequest, Box<dyn Error>> {
    Ok(parse_request(request_bytes(inputs).as_bytes())?)
}

fn request_bytes(inputs: &[(&str, &[u8])]) -> String {
    let declarations = inputs
        .iter()
        .map(|(name, bytes)| {
            format!(
                r#"{{"name":"{name}","contract_id":"kamerton:tensorpack:1.0","media_type":"application/vnd.kamerton.tensorpack.v1","path":"{name}.tensorpack","byte_count":"{}","sha256":"{}"}}"#,
                bytes.len(),
                sha256_hex(bytes)
            )
        })
        .collect::<Vec<_>>()
        .join(",");
    format!(
        r#"{{"contract_id":"kamerton:engine_protocol:1.0","request_id":"memory-1","verb":"forward","output_directory":"outputs","requested_execution":{{"engine_id":"rust_educational","backend_id":"cpu_scalar","provider_id":"project_owned_scalar","configuration_id":"rust_educational_cpu_scalar_fp32","target_id":"cpu","device_id":"host_cpu","master_dtype":"fp32","compute_dtype":"fp32","accumulation_dtype":"fp32","storage_dtype":"fp32","materialization_permission":"forbid"}},"allow_substitution":false,"configuration":{{}},"inputs":[{declarations}],"expected_outputs":[{{"name":"output","contract_id":"kamerton:tensorpack:1.0","media_type":"application/vnd.kamerton.tensorpack.v1","path":"outputs/output.tensorpack"}}]}}"#
    )
}
