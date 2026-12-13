//! Producer-report decoding, freeze-leaf parsing, apply admission and the phase authority.

use std::collections::HashSet;
use std::error::Error;

use kamerton_contracts::v1::{
    ArtifactReference, ENGINE_PROTOCOL_CONTRACT_ID, EngineReport, EngineReportValues,
    ExecutionConfiguration, ProtocolJsonValue, serialize_report,
};

use super::apply_inputs::freeze_ordinals;
use super::apply_request;
use super::outcome_report::empty_provenance;
use super::parse_request;
use super::phase_authority::{TransactionIdentity, next_generation};
use super::producer_report::{ProducerReport, ProducerReportError};
use super::request_test_support::{DIGEST, EXECUTION, replace_last};

fn execution() -> Result<ExecutionConfiguration, Box<dyn Error>> {
    let request = parse_request(request_bytes("", "").as_bytes())?;
    Ok(request.requested_execution().clone())
}

fn request_bytes(inputs: &str, outputs: &str) -> String {
    let optimizer = r#"{"beta_one":0.8999999761581421,"beta_two":0.9990000128746033,"learning_rate":0.009999999776482582,"optimizer_epsilon":9.99999993922529e-9,"optimizer_variant":"adamw32","variant_payload":{},"weight_decay":0.10000000149011612}"#;
    let model = r#"{"block_count":1,"input_width":1,"intermediate_width":1,"model_width":1,"output_bias":true,"output_width":1,"rms_epsilon":9.999999974752427e-7}"#;
    format!(
        r#"{{"allow_substitution":false,"configuration":{{"contract_id":"kamerton:configuration:1.0","execution_configuration":{EXECUTION},"model_configuration":{model},"optimizer_configuration":{optimizer},"workload_configuration":{{"batch_size":1,"loss_identity":"mean_squared_error"}}}},"contract_id":"kamerton:engine_protocol:1.0","expected_outputs":[{outputs}],"inputs":[{inputs}],"output_directory":"outputs","request_id":"apply-1","requested_execution":{EXECUTION},"verb":"apply-optimizer"}}"#
    )
}

fn report(status: &str, exit_code: i32) -> Result<Vec<u8>, Box<dyn Error>> {
    let reference = ArtifactReference::new(
        "gradient_snapshot".into(),
        "kamerton:tensorpack:1.0".into(),
        "application/vnd.kamerton.tensorpack.v1".into(),
        "outputs/gradient_snapshot.bin".into(),
        "8".into(),
        DIGEST.into(),
    );
    let execution = execution()?;
    let report = EngineReport::new(EngineReportValues {
        contract_id: ENGINE_PROTOCOL_CONTRACT_ID.into(),
        request_id: "backward-1".into(),
        request_sha256: DIGEST.into(),
        verb: "backward".into(),
        status: status.into(),
        exit_code,
        requested_execution: execution.clone(),
        resolved_execution: execution,
        inputs: Box::new([]),
        outputs: vec![reference].into_boxed_slice(),
        refusal: None,
        error: None,
        capabilities: None,
        provenance: empty_provenance(),
    });
    Ok(serialize_report(&report)?)
}

/// Returns `text` with its first output reference repeated, so one role is bound twice.
fn repeated_output(text: &str) -> String {
    let marker = "\"outputs\":[";
    let Some(start) = text.find(marker).map(|at| at + marker.len()) else {
        return text.to_owned();
    };
    let end = text[start..].find('}').map_or(start, |at| start + at + 1);
    format!("{},{}{}", &text[..end], &text[start..end], &text[end..])
}

/// Copies of one canonical successful report that each break exactly one closed rule.
fn broken_reports(text: &str) -> [String; 11] {
    let protocol = "\"contract_id\":\"kamerton:engine_protocol:1.0\"";
    [
        text.replacen("\"status\":\"success\"", "\"status\":\"failed\"", 1),
        text.replacen("\"exit_code\":0", "\"exit_code\":1", 1),
        text.replacen("\"refusal\":null", "\"refusal\":\"refused\"", 1),
        replace_last(text, "\"hip_device_0\"", "\"hip_device_0_1\""),
        text.replacen(
            &format!("\"request_sha256\":\"{DIGEST}\""),
            &format!("\"request_sha256\":\"{}\"", "A".repeat(64)),
            1,
        ),
        text.replacen(protocol, &protocol.replace("1.0", "0.9"), 1),
        text.replacen(
            "{\"capabilities\"",
            "{\"annotation\":null,\"capabilities\"",
            1,
        ),
        text.replacen(
            "\"provenance\":{",
            "\"provenance\":{\"annotation\":null,",
            1,
        ),
        text.replacen("\"selftest\":null,", "", 1),
        text.replacen(",\"contract_id\"", ", \"contract_id\"", 1),
        repeated_output(text),
    ]
}

#[test]
fn should_decode_only_the_closed_successful_report_when_a_producer_report_is_read()
-> Result<(), Box<dyn Error>> {
    // Given: one canonical successful report, a failed one, and copies that each break one
    // rule: status, exit code, null members, resolved execution, request digest, contract,
    // closed fields, closed provenance (extra and missing member), canonical spelling and one
    // role per artifact.
    let valid = report("success", 0)?;
    let broken = broken_reports(&String::from_utf8(valid.clone())?);
    let failed = report("failed", 1)?;

    // When: each is decoded as a producer report.
    let decoded = ProducerReport::decode(&valid).map_err(|error| format!("{error:?}"))?;
    let execution = execution()?;
    let refused = broken
        .iter()
        .map(|text| text.as_bytes())
        .chain([failed.as_slice()])
        .enumerate()
        .map(|(index, bytes)| {
            assert_ne!(bytes, valid.as_slice());
            match ProducerReport::decode(bytes)
                .and_then(|report| report.require_execution(&execution))
            {
                Err(ProducerReportError::Unbound(_)) => index < 4 || index == 11,
                Err(ProducerReportError::Malformed(_)) => (4..11).contains(&index),
                Ok(()) => false,
            }
        })
        .collect::<Vec<_>>();

    // Then: only the closed canonical success decodes, with its verb and outputs.
    assert_eq!(decoded.verb(), "backward");
    assert!(decoded.output("gradient_snapshot").is_some());
    assert_eq!(
        decoded.provenance("update_evidence"),
        Some(&ProtocolJsonValue::Null)
    );
    assert_eq!(refused, [true; 12]);
    Ok(())
}

#[test]
fn should_accept_only_canonical_decimal_ordinals_when_a_freeze_leaf_is_parsed() {
    // Given: one valid leaf and four malformed spellings.
    let valid = br#"{"frozen_cohort_ordinals":["0","12"]}"#;
    let invalid: [&[u8]; 4] = [
        br#"{"frozen_cohort_ordinals":["012"]}"#,
        br#"{"frozen_cohort_ordinals":[12]}"#,
        br#"{"frozen_cohort_ordinals": []}"#,
        br#"{"active_cohort_ordinals":[]}"#,
    ];

    // When: each leaf is parsed.
    let parsed = freeze_ordinals(valid);
    let refused = invalid.map(|bytes| freeze_ordinals(bytes).is_err());

    // Then: the valid leaf yields its ordinals and every malformed spelling is refused.
    assert_eq!(parsed, Ok(vec![0, 12]));
    assert_eq!(refused, [true, true, true, true]);
}

#[test]
fn should_admit_the_last_reset_event_only_under_its_contract_when_apply_names_it()
-> Result<(), Box<dyn Error>> {
    // Given: a complete apply request that also supplies last_reset_event, and a copy that
    // declares that role as a TensorPack.
    let protocol = ("kamerton:engine_protocol:1.0", "application/json");
    let state = ("kamerton:optimizer_state:1.0", "application/json");
    let tensorpack = (
        "kamerton:tensorpack:1.0",
        "application/vnd.kamerton.tensorpack.v1",
    );
    let roles = [
        ("freeze_selection", protocol),
        ("gradient_snapshot", tensorpack),
        ("gradient_snapshot_report", protocol),
        (
            "initialization_record",
            ("kamerton:initialization:1.0", "application/json"),
        ),
        ("last_reset_event", protocol),
        ("optimizer_state", state),
        ("optimizer_state_tensorpack", tensorpack),
        ("parameters", tensorpack),
        ("neuron_reset_ledger", state),
    ];
    let inputs = roles
        .iter()
        .map(|(role, (contract, media))| {
            format!(r#"{{"byte_count":"8","contract_id":"{contract}","media_type":"{media}","name":"{role}","path":"{role}.bin","sha256":"{DIGEST}"}}"#)
        })
        .collect::<Vec<_>>()
        .join(",");
    let outputs = apply_request::OUTPUTS
        .iter()
        .map(|(role, (contract, media))| {
            format!(r#"{{"contract_id":"{contract}","media_type":"{media}","name":"{role}","path":"outputs/{role}.bin"}}"#)
        })
        .collect::<Vec<_>>()
        .join(",");
    let mistyped = inputs.replacen(
        r#""contract_id":"kamerton:engine_protocol:1.0","media_type":"application/json","name":"last_reset_event""#,
        r#""contract_id":"kamerton:tensorpack:1.0","media_type":"application/vnd.kamerton.tensorpack.v1","name":"last_reset_event""#,
        1,
    );
    let requests = [
        parse_request(request_bytes(&inputs, &outputs).as_bytes())?,
        parse_request(request_bytes(&mistyped, &outputs).as_bytes())?,
    ];

    // When: each apply shape is admitted.
    let admitted = requests.map(|request| apply_request::admit(&request).is_ok());

    // Then: the optional role is served under its contract and refused under another.
    assert_eq!(admitted, [true, false]);
    Ok(())
}

/// Copies of `base` that each change one bound field, including bytes moved across a field
/// boundary and a frozen ordinal of the same count.
fn changed_identities(base: TransactionIdentity<'_>) -> [TransactionIdentity<'_>; 8] {
    let other = "2222222222222222222222222222222222222222222222222222222222222222";
    [
        TransactionIdentity {
            configuration_sha256: other,
            ..base
        },
        TransactionIdentity {
            source_generation: other,
            ..base
        },
        TransactionIdentity {
            input: ("9", DIGEST),
            ..base
        },
        TransactionIdentity {
            input: ("8", other),
            ..base
        },
        TransactionIdentity {
            target: ("9", DIGEST),
            ..base
        },
        TransactionIdentity {
            target: ("8", other),
            ..base
        },
        TransactionIdentity {
            frozen_ordinals: &[],
            ..base
        },
        TransactionIdentity {
            frozen_ordinals: &[1],
            ..base
        },
    ]
}

#[test]
fn should_mint_the_same_generation_only_for_the_same_transaction() -> Result<(), Box<dyn Error>> {
    // Given: one transaction identity and copies that each change one bound field.
    let base = TransactionIdentity {
        configuration_sha256: DIGEST,
        source_generation: DIGEST,
        input: ("8", DIGEST),
        target: ("8", DIGEST),
        frozen_ordinals: &[0],
    };
    let changed = changed_identities(base);

    // When: each identity mints its generation.
    let mint = |identity: &TransactionIdentity<'_>| {
        next_generation(identity).map_err(|failure| failure.message)
    };
    let minted = mint(&base)?;
    let again = mint(&base)?;
    let mut generations = vec![minted.clone()];
    for identity in &changed {
        generations.push(mint(identity)?);
    }

    // Then: equal identities mint equal generations and every change mints a distinct one.
    assert_eq!(minted, again);
    let distinct = generations.iter().collect::<HashSet<_>>();
    assert_eq!(distinct.len(), changed.len() + 1);
    Ok(())
}

#[test]
fn should_keep_generation_when_original_content_is_rebound_to_other_paths_and_step_roles()
-> Result<(), Box<dyn Error>> {
    // Given: the same original input/target authority, with different artifact paths and phase roles.
    let artifact = |role: &str, path: &str| {
        ArtifactReference::new(
            role.into(),
            "kamerton:tensorpack:1.0".into(),
            "application/vnd.kamerton.tensorpack.v1".into(),
            path.into(),
            "8".into(),
            DIGEST.into(),
        )
    };
    let original = [
        artifact("input", "one/input.bin"),
        artifact("target", "one/target.bin"),
    ];
    let rebound = [
        artifact("step_00000007_input", "two/batch.bin"),
        artifact("step_00000007_target", "two/labels.bin"),
    ];
    let mint = |artifacts: &[ArtifactReference; 2]| {
        next_generation(&TransactionIdentity {
            configuration_sha256: DIGEST,
            source_generation: DIGEST,
            input: (artifacts[0].byte_count(), artifacts[0].sha256()),
            target: (artifacts[1].byte_count(), artifacts[1].sha256()),
            frozen_ordinals: &[0],
        })
        .map_err(|failure| failure.message)
    };
    // When: original content is rebound to different paths and step role names.
    // Then: only phase-stable content enters the engine-private transaction tuple.
    assert_ne!(original[0].path(), rebound[0].path());
    assert_ne!(original[0].name(), rebound[0].name());
    assert_eq!(mint(&original)?, mint(&rebound)?);
    Ok(())
}
