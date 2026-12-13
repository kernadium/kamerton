//! Exact inspect request admission and real checkpoint-only evaluation without runtime work.
use super::request_test_support::{PROTOCOL, STATE, TENSORPACK};
use super::{inspect_request, inspection_json, parse_request};
use crate::engine::optimizer_reset_test_support::reset_configuration;
use crate::runner::diagnostic_snapshot::OrdinaryEngineSnapshot;
use cubecl::cpu::CpuDevice;
use kamerton_configuration::{AdmittedConfiguration, OptimizerVariant};
use kamerton_contracts::v1::{ProtocolJsonValue, parse_json};
use kamerton_cryptography::sha256_hex;
use kamerton_diagnostics::{
    DiagnosticEvidenceDisposition, DiagnosticInspectionRequest, ReadOnlyDiagnosticEngineSnapshot,
};
use std::error::Error;

type Role = (&'static str, (&'static str, &'static str));

fn request(inputs: &[Role], output: Role) -> Result<String, Box<dyn Error>> {
    let configuration = reset_configuration(2, 2, OptimizerVariant::AdamW32)?;
    let document = parse_json(&configuration.serialize()?)?;
    let execution =
        kamerton_contracts::v1::snapshot_json::field(&document, "execution_configuration")
            .ok_or("execution")?;
    let execution = String::from_utf8(kamerton_contracts::v1::canonicalize_protocol_json(
        &execution,
    )?)?;
    let configuration = String::from_utf8(configuration.serialize()?)?;
    let inputs = inputs.iter().map(|(role, (contract, media))| {
        format!(r#"{{"byte_count":"8","contract_id":"{contract}","media_type":"{media}","name":"{role}","path":"{role}.bin","sha256":"{}"}}"#, "1".repeat(64))
    }).collect::<Vec<_>>().join(",");
    let (role, (contract, media)) = output;
    Ok(format!(
        r#"{{"allow_substitution":false,"configuration":{configuration},"contract_id":"kamerton:engine_protocol:1.0","expected_outputs":[{{"contract_id":"{contract}","media_type":"{media}","name":"{role}","path":"outputs/{role}.json"}}],"inputs":[{inputs}],"output_directory":"outputs","request_id":"inspect-1","requested_execution":{execution},"verb":"inspect"}}"#
    ))
}

#[test]
fn should_admit_only_complete_evidence_pairs_when_inspect_is_requested()
-> Result<(), Box<dyn Error>> {
    // Given: exact parameters, each optional pair, and neighboring one-rule mutations.
    let base = [("parameters", TENSORPACK)];
    let output = ("diagnostic_snapshot", PROTOCOL);
    let pairs = [
        [
            ("activation_cache", TENSORPACK),
            ("activation_cache_report", PROTOCOL),
        ],
        [
            ("gradient_snapshot", TENSORPACK),
            ("gradient_snapshot_report", PROTOCOL),
        ],
        [
            ("diagnostic_capture", TENSORPACK),
            ("diagnostic_capture_report", PROTOCOL),
        ],
        [
            ("optimizer_state", STATE),
            ("optimizer_state_tensorpack", TENSORPACK),
        ],
    ];
    let mut shapes = vec![(base.to_vec(), output, Some(None))];
    for pair in pairs {
        let mut complete = base.to_vec();
        complete.extend(pair);
        shapes.push((
            complete,
            output,
            Some(
                (!matches!(
                    pair[0].0,
                    "gradient_snapshot"
                        | "activation_cache"
                        | "optimizer_state"
                        | "diagnostic_capture"
                ))
                .then_some(pair[0].0),
            ),
        ));
        for half in pair {
            let mut partial = base.to_vec();
            partial.push(half);
            shapes.push((partial, output, None));
        }
    }
    shapes.extend([
        (vec![], output, None),
        (vec![("parameters", PROTOCOL)], output, None),
        (
            vec![("parameters", TENSORPACK), ("input", TENSORPACK)],
            output,
            None,
        ),
        (base.to_vec(), ("diagnostic_snapshot", TENSORPACK), None),
        (base.to_vec(), ("output", PROTOCOL), None),
    ]);
    for (index, (inputs, output, expected)) in shapes.iter().enumerate() {
        // When: the closed request DTO is parsed and the inspect shape is admitted.
        let request = parse_request(request(inputs, *output)?.as_bytes())?;
        let observed = inspect_request::admit(&request)
            .ok()
            .map(|admitted| admitted.unserved_group);
        // Then: only the mandatory role and complete correctly typed pairs are admitted.
        assert_eq!(observed, *expected, "inspect-shape-{index}");
    }
    Ok(())
}

#[test]
fn should_evaluate_parameter_metrics_without_runtime_work_when_optional_evidence_is_absent()
-> Result<(), Box<dyn Error>> {
    // Given: both existing stored dtype parameter-only inspection cases.
    // When: each case consumes authenticated parameter bytes through the read-only adapter.
    for dtype in ["fp32", "bf16"] {
        inspect_parameters(dtype)?;
    }
    // Then: the helper checks parameter metrics and explicit absent-evidence cells.
    Ok(())
}

fn inspect_parameters(dtype: &str) -> Result<(), Box<dyn Error>> {
    // Given: real loaded-state parameter bytes and their admitted storage configuration.
    let bytes =
        String::from_utf8(reset_configuration(2, 2, OptimizerVariant::AdamW32)?.serialize()?)?
            .replace(
                "\"compute_dtype\":\"fp32\"",
                &format!("\"compute_dtype\":\"{dtype}\""),
            )
            .replace(
                "\"storage_dtype\":\"fp32\"",
                &format!("\"storage_dtype\":\"{dtype}\""),
            )
            .into_bytes();
    let configuration =
        AdmittedConfiguration::admit(&bytes, bytes.len() as u64, &sha256_hex(&bytes))?;
    let state = crate::runner::when_training_state_is_composed_tests::training_from_configuration(
        &cubecl::Device::Cpu(CpuDevice),
        configuration,
    )?;
    let configuration = state.configuration();
    let dump = crate::dump_state(state.engine())?;
    crate::transfer_observation::take();
    // When: inspect consumes only those authenticated bytes through its read-only adapter.
    let snapshot = OrdinaryEngineSnapshot::capture(
        configuration,
        (
            dump.bytes(),
            dump.artifact().byte_count(),
            dump.artifact().sha256(),
        ),
    )?;
    let inspection = kamerton_diagnostics::inspect(DiagnosticInspectionRequest::new(
        configuration,
        &snapshot,
        None,
    ))?;
    let artifact = kamerton_contracts::v1::ArtifactReference::new(
        "parameters".into(),
        TENSORPACK.0.into(),
        TENSORPACK.1.into(),
        "parameters.tpk".into(),
        dump.artifact().byte_count().to_string().into(),
        dump.artifact().sha256().into(),
    );
    let encoded = inspection_json::project(
        &inspection,
        snapshot.parameter_generation_id(),
        &[artifact],
        configuration.model_configuration().block_count() as u64,
    )
    .map_err(|failure| failure.message)?;
    // Then: the complete result has observed parameter metrics and explicit absent-evidence cells.
    assert_eq!(crate::transfer_observation::take(), Default::default());
    assert_eq!(
        snapshot.parameter_generation_id(),
        dump.artifact().parameter_fingerprint().as_str()
    );
    assert!(!inspection.metrics().is_empty());
    assert!(
        inspection
            .metrics()
            .iter()
            .any(|metric| metric.disposition() == DiagnosticEvidenceDisposition::Observed)
    );
    assert!(
        inspection
            .metrics()
            .iter()
            .any(|metric| metric.disposition() == DiagnosticEvidenceDisposition::NoEvidence)
    );
    let parsed = parse_json(&encoded)?;
    assert_eq!(parsed.object_members().map(<[_]>::len), Some(7));
    let metrics =
        kamerton_contracts::v1::snapshot_json::field(&parsed, "metrics").ok_or("metrics")?;
    assert!(
        matches!(metrics, ProtocolJsonValue::Array(rows) if rows.len() == inspection.metrics().len())
    );
    Ok(())
}
