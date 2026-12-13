//! Closed-count and role controls; these checks execute no model or numerical operator.

use super::CONTROL_ROLE;
use super::{
    ArtifactReference, ENGINE_PROTOCOL_CONTRACT_ID, EngineRequest, RequestDispatchError,
    forward_count, sources,
};
use kamerton_contracts::v1::{
    EngineRequestValues, ExecutionConfiguration, ExecutionConfigurationValues, OutputDeclaration,
    ProtocolJsonValue,
};
use rstest::rstest;

#[rstest]
#[case::maximum(3, 2_147_483_647, true)]
#[case::maximum_k(2045, 2_147_483_647, true)]
#[case::excess_k(2046, 2_147_483_647, false)]
#[case::below_k(3, 2, false)]
#[case::zero(1, 0, false)]
#[case::excess_maximum(1, 2_147_483_648, false)]
fn should_admit_only_scalar_forward_maxima_when_session_mode_preserves_input_bounds(
    #[case] inputs: usize,
    #[case] maximum: u64,
    #[case] accepted: bool,
) {
    // Given: canonical work metadata; K is bounded independently of the declared maximum.
    let bytes = format!(
        "{{\"forward_count\":{maximum},\"schema\":\"kamerton.forward-sequence-control/v1\"}}"
    );
    // When: the session decoder admits the maximum without constructing a numerical owner.
    let observed = super::ForwardWork::decode(
        bytes.as_bytes(),
        inputs,
        kamerton_runner_support::ordinary_session::SessionWorkMode::PositivePrefix,
    );
    // Then: widening sessions neither widens K nor changes ordinary single-request admission.
    assert_eq!(observed.is_ok(), accepted);
    if maximum > super::MAXIMUM_FORWARD_COUNT as u64 {
        assert!(forward_count(bytes.as_bytes(), inputs).is_err());
    }
}

#[rstest]
#[case::one(1, 1)]
#[case::two_cycles(2, 4)]
#[case::maximum(2045, 4096)]
fn should_accept_bounded_integer_count_when_control_is_canonical(
    #[case] inputs: usize,
    #[case] count: usize,
) {
    // Given: the exact current two-field control and an admitted K.
    let bytes = format!(
        "{{\"forward_count\":{count},\"schema\":\"kamerton.forward-sequence-control/v1\"}}"
    );
    // When: the closed work input is admitted before tensors are read.
    let observed = forward_count(bytes.as_bytes(), inputs);
    // Then: actual work count stays independent from K and has no benchmark-specific flag.
    assert_eq!(observed, Ok(count));
}

#[rstest]
#[case::zero("0", 1)]
#[case::too_short("1", 2)]
#[case::too_long("4097", 2)]
#[case::fractional("2.0", 2)]
#[case::boolean("true", 2)]
#[case::string("\"2\"", 2)]
#[case::no_inputs("2", 0)]
#[case::too_many_inputs("4096", 2046)]
fn should_refuse_invalid_count_when_control_exceeds_closed_domain(
    #[case] count: &str,
    #[case] inputs: usize,
) {
    // Given: one adjacent malformed or out-of-bound work control.
    let bytes = format!(
        "{{\"forward_count\":{count},\"schema\":\"kamerton.forward-sequence-control/v1\"}}"
    );
    // When: the count is admitted without allocating any numerical state.
    let observed = forward_count(bytes.as_bytes(), inputs);
    // Then: the failure remains an ordinary forward usage/configuration error.
    assert!(matches!(
        observed,
        Err(RequestDispatchError::InvalidForwardRequest(_))
    ));
}

#[rstest]
#[case::missing_schema(br#"{"forward_count":2}"#)]
#[case::wrong_schema(br#"{"forward_count":2,"schema":"other"}"#)]
#[case::noncanonical(br#"{"schema":"kamerton.forward-sequence-control/v1","forward_count":2}"#)]
#[case::extra_field(
    br#"{"extra":0,"forward_count":2,"schema":"kamerton.forward-sequence-control/v1"}"#
)]
#[case::duplicate(
    br#"{"forward_count":2,"forward_count":2,"schema":"kamerton.forward-sequence-control/v1"}"#
)]
fn should_refuse_malformed_control_when_schema_or_canonical_bytes_differ(#[case] bytes: &[u8]) {
    // Given: an adjacent malformed control with otherwise plausible count.
    // When: exact current canonical JSON admission is applied.
    let observed = forward_count(bytes, 2);
    // Then: no best-effort fallback or unknown-field interpretation is accepted.
    assert!(observed.is_err());
}

fn request(roles: &[(&str, &str)]) -> EngineRequest {
    let inputs = roles
        .iter()
        .map(|(name, digest)| {
            let protocol = *name == CONTROL_ROLE;
            ArtifactReference::new(
                (*name).into(),
                if protocol {
                    ENGINE_PROTOCOL_CONTRACT_ID
                } else {
                    kamerton_tensorpack::CONTRACT_ID
                }
                .into(),
                if protocol {
                    "application/json"
                } else {
                    kamerton_tensorpack::MEDIA_TYPE
                }
                .into(),
                (*name).into(),
                "64".into(),
                digest.repeat(64).into(),
            )
        })
        .collect();
    request_with_inputs(inputs)
}

fn request_with_inputs(inputs: Box<[ArtifactReference]>) -> EngineRequest {
    EngineRequest::new(EngineRequestValues {
        contract_id: ENGINE_PROTOCOL_CONTRACT_ID.into(),
        request_id: "roles".into(),
        verb: "forward".into(),
        output_directory: "out".into(),
        requested_execution: ExecutionConfiguration::new(ExecutionConfigurationValues {
            engine_id: "test".into(),
            backend_id: "cpu".into(),
            provider_id: "owned".into(),
            configuration_id: "test".into(),

            target_id: "cpu".into(),
            device_id: "host_cpu".into(),
            master_dtype: "fp32".into(),
            compute_dtype: "bf16".into(),
            accumulation_dtype: "fp32".into(),
            storage_dtype: "bf16".into(),
            materialization_permission: "forbid".into(),
        }),
        allow_substitution: false,
        configuration: ProtocolJsonValue::Object(Box::new([])),
        inputs,
        expected_outputs: vec![OutputDeclaration::new(
            "output".into(),
            kamerton_tensorpack::CONTRACT_ID.into(),
            kamerton_tensorpack::MEDIA_TYPE.into(),
            "out/output".into(),
        )]
        .into_boxed_slice(),
    })
}

fn control_payload(malformed: bool) -> &'static [u8] {
    if malformed {
        b"{"
    } else {
        br#"{"forward_count":1,"schema":"kamerton.forward-sequence-control/v1"}"#
    }
}

fn control_inputs(
    base: &EngineRequest,
    bytes: &[u8],
    wrong_digest: bool,
) -> Box<[ArtifactReference]> {
    base.inputs()
        .iter()
        .map(|reference| {
            if reference.name() == CONTROL_ROLE {
                ArtifactReference::new(
                    CONTROL_ROLE.into(),
                    ENGINE_PROTOCOL_CONTRACT_ID.into(),
                    "application/json".into(),
                    CONTROL_ROLE.into(),
                    bytes.len().to_string().into(),
                    if wrong_digest {
                        "0".repeat(64)
                    } else {
                        kamerton_cryptography::sha256_hex(bytes)
                    }
                    .into(),
                )
            } else {
                reference.clone()
            }
        })
        .collect()
}

fn verify_control_outcome(
    observed: Result<Option<usize>, crate::operation_error::OperationFailure>,
    write_control: bool,
    wrong_digest: bool,
    malformed: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    use crate::operation_error::OperationFailureClass;
    if write_control && !wrong_digest && !malformed {
        assert_eq!(observed.map_err(|e| format!("{e:?}"))?, Some(1));
    } else {
        let failure = observed.err().ok_or("invalid control must refuse")?;
        assert!(matches!(
            (&failure.class, malformed),
            (OperationFailureClass::Usage, true) | (OperationFailureClass::Io, false)
        ));
    }
    Ok(())
}

#[rstest]
#[case::valid(true, false, false)]
#[case::missing(false, false, false)]
#[case::digest(true, true, false)]
#[case::malformed(true, false, true)]
fn should_preserve_control_authentication_failure_classes_before_numerical_files_are_opened(
    #[case] write_control: bool,
    #[case] wrong_digest: bool,
    #[case] malformed: bool,
    #[values(false, true)] memory: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    // Given: real control file authority, with no parameter/input files ever materialized.
    let root = std::env::temp_dir().join(format!(
        "kamerton-forward-control-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir(&root)?;
    let bytes = control_payload(malformed);
    if write_control {
        std::fs::write(root.join(CONTROL_ROLE), bytes)?;
    }
    let base = request(&[
        ("parameters", "a"),
        (CONTROL_ROLE, "b"),
        ("step_00000000_input", "c"),
    ]);
    let request = request_with_inputs(control_inputs(&base, bytes, wrong_digest));
    // When: the actual input authenticator reads only the declared control.
    let supplied = if write_control {
        vec![(CONTROL_ROLE, bytes)]
    } else {
        vec![]
    };
    let observed = if memory {
        super::authenticate_memory_control(&request, &supplied)
    } else {
        super::authenticate_control(&root.join("request.json"), &request)
    };
    // Then: genuine byte/file errors are I/O, authenticated malformed control is usage.
    assert!(!root.join("parameters").exists());
    assert!(!root.join("step_00000000_input").exists());
    std::fs::remove_dir_all(&root)?;
    verify_control_outcome(observed, write_control, wrong_digest, malformed)
}

#[test]
fn should_order_distinct_inputs_when_request_inventory_is_shuffled()
-> Result<(), RequestDispatchError> {
    // Given: two distinct K inputs declared in reverse order with weights and control.
    let request = request(&[
        ("parameters", "a"),
        (CONTROL_ROLE, "b"),
        ("step_00000001_input", "d"),
        ("step_00000000_input", "c"),
    ]);
    // When: the bounded cycle roster is admitted without materializing any input.
    let observed = sources(&request)?;
    // Then: only numerical contiguous ordinal order governs repeated execution.
    assert_eq!(
        observed
            .iter()
            .map(|source| source.name())
            .collect::<Vec<_>>(),
        ["step_00000000_input", "step_00000001_input"]
    );
    Ok(())
}

#[rstest]
#[case::missing_control(vec![("parameters", "a"), ("step_00000000_input", "c")])]
#[case::missing_parameters(vec![(CONTROL_ROLE, "b"), ("step_00000000_input", "c")])]
#[case::duplicate_role(vec![("parameters", "a"), (CONTROL_ROLE, "b"), (CONTROL_ROLE, "b"), ("step_00000000_input", "c")])]
#[case::gap(vec![("parameters", "a"), (CONTROL_ROLE, "b"), ("step_00000001_input", "c")])]
#[case::repeated_identity(vec![("parameters", "a"), (CONTROL_ROLE, "b"), ("step_00000000_input", "c"), ("step_00000001_input", "c")])]
#[case::short_ordinal(vec![("parameters", "a"), (CONTROL_ROLE, "b"), ("step_0_input", "c")])]
#[case::foreign_target(vec![("parameters", "a"), (CONTROL_ROLE, "b"), ("step_00000000_input", "c"), ("target", "d")])]
#[case::no_inputs(vec![("parameters", "a"), (CONTROL_ROLE, "b")])]
fn should_refuse_invalid_roster_when_forward_sequence_roles_are_not_closed(
    #[case] roles: Vec<(&str, &str)>,
) {
    // Given: one invalid adjacent input roster from the registered role grammar.
    let request = request(&roles);
    // When: sequence roles and distinct content identities are admitted.
    let observed = sources(&request);
    // Then: no model load or tensor decode is needed to reject the request.
    assert!(matches!(
        observed,
        Err(RequestDispatchError::InvalidForwardRequest(_))
    ));
}
