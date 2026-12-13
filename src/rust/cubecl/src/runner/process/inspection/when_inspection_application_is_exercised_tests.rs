//! Host-side CubeCL read-only inspect application preparation and refusal classification.

use std::error::Error;

use kamerton_contracts::v1::ProtocolJsonValue;
use kamerton_runner_support::authenticate_memory_inputs;

use super::gradient_snapshot::SnapshotKind;
use super::inspect_application::{capture_failure, prepare};
use super::operation_failure::OperationFailureClass;
use super::request_test_support::{
    PROTOCOL, TENSORPACK, artifact_ref, envelope_request, producer_report_bytes,
};
use super::snapshot_lineage_test_support::{
    build_cpu_snapshot_artifacts, class_of, project_backward_snapshot, snap_provenance,
};
use crate::engine::CubeClRuntimeRoute;
use crate::runner::diagnostic_snapshot::CubeClDiagnosticCaptureError;
use crate::{CubeClEngineStateError, CubeClParameterInitializationError};

const EXEC_SHA: &str = "8888888888888888888888888888888888888888888888888888888888888888";

fn build_backward_report(
    a: &super::snapshot_lineage_test_support::CpuSnapshotArtifacts,
    p_ref: &kamerton_contracts::v1::ArtifactReference,
    g_ref: &kamerton_contracts::v1::ArtifactReference,
) -> Result<Vec<u8>, Box<dyn Error>> {
    let i_ref = artifact_ref("input", TENSORPACK, &a.input);
    let t_ref = artifact_ref("target", TENSORPACK, &a.target);
    let bwd_rec = project_backward_snapshot(
        "backward",
        a,
        SnapshotKind::Gradient,
        (&a.grad, g_ref),
        EXEC_SHA,
    )?;
    producer_report_bytes(
        "backward",
        vec![p_ref.clone(), i_ref, t_ref],
        vec![g_ref.clone()],
        snap_provenance(
            vec![bwd_rec],
            ProtocolJsonValue::Null,
            ProtocolJsonValue::Null,
        ),
    )
}

#[test]
fn should_prepare_diagnostic_snapshot_for_parameters_only_and_bound_gradients_on_cpu()
-> Result<(), Box<dyn Error>> {
    // Given: real CPU parameters, real gradients, and a projected backward producer report.
    let a = build_cpu_snapshot_artifacts(false, 0x77)?;
    let p_ref = artifact_ref("parameters", TENSORPACK, &a.params);
    let g_ref = artifact_ref("gradient_snapshot", TENSORPACK, &a.grad);
    let report = build_backward_report(&a, &p_ref, &g_ref)?;
    let diag_out = &[("diagnostic_snapshot", PROTOCOL)];
    let params_req = envelope_request("inspect", &a.cfg, vec![p_ref.clone()], diag_out)?;
    let params_auth =
        authenticate_memory_inputs(&params_req, &[("parameters", &a.params)], &["parameters"])
            .map_err(|e| format!("{e:?}"))?;
    let grad_req = envelope_request(
        "inspect",
        &a.cfg,
        vec![
            p_ref,
            g_ref,
            artifact_ref("gradient_snapshot_report", PROTOCOL, &report),
        ],
        diag_out,
    )?;
    let grad_entries = [
        ("parameters", a.params.as_slice()),
        ("gradient_snapshot", &a.grad),
        ("gradient_snapshot_report", &report),
    ];
    let grad_auth = authenticate_memory_inputs(
        &grad_req,
        &grad_entries,
        &[
            "parameters",
            "gradient_snapshot",
            "gradient_snapshot_report",
        ],
    )
    .map_err(|e| format!("{e:?}"))?;
    // When: prepare both parameters-only and gradient-bound inspect snapshots without GPU work.
    let route = CubeClRuntimeRoute::CpuDiagnostic;
    let (p_members, p_prov) =
        prepare(&params_req, &params_auth, route, None).map_err(|e| e.message)?;
    let (g_members, _) = prepare(&grad_req, &grad_auth, route, None).map_err(|e| e.message)?;
    // Then: both publish canonical diagnostic_snapshot JSON and gradient mode records gradient metrics.
    assert_eq!(
        (p_members.len(), p_members[0].name()),
        (1, "diagnostic_snapshot")
    );
    assert_eq!(
        (g_members.len(), g_members[0].name()),
        (1, "diagnostic_snapshot")
    );
    assert_eq!(p_prov, super::outcome_report::empty_provenance());
    let p_json = super::json_parser::parse_json(p_members[0].bytes())?;
    let g_json = super::json_parser::parse_json(g_members[0].bytes())?;
    assert_eq!(
        p_json.string_member("parameter_generation_id"),
        Some(a.gen_id.as_str())
    );
    assert_eq!(
        g_json.string_member("parameter_generation_id"),
        Some(a.gen_id.as_str())
    );
    assert_ne!(p_members[0].bytes(), g_members[0].bytes());
    Ok(())
}

#[test]
fn should_refuse_invalid_inspect_requests_and_classify_capture_failures()
-> Result<(), Box<dyn Error>> {
    // Given: malformed inspect envelopes (missing output, unauthenticated params) and capture errors.
    let a = build_cpu_snapshot_artifacts(false, 0x78)?;
    let p_ref = artifact_ref("parameters", TENSORPACK, &a.params);
    let no_out_req = envelope_request("inspect", &a.cfg, vec![p_ref.clone()], &[])?;
    let valid_req = envelope_request(
        "inspect",
        &a.cfg,
        vec![p_ref],
        &[("diagnostic_snapshot", PROTOCOL)],
    )?;
    let unauth = authenticate_memory_inputs(&valid_req, &[("parameters", &a.params)], &[])
        .map_err(|e| format!("{e:?}"))?;
    let capture_cases = [
        (
            CubeClDiagnosticCaptureError::EngineState(
                CubeClEngineStateError::ParameterInventoryMismatch,
            ),
            OperationFailureClass::Usage,
        ),
        (
            CubeClDiagnosticCaptureError::EngineState(
                CubeClEngineStateError::ArtifactByteCountMismatch {
                    declared: 16,
                    actual: 8,
                },
            ),
            OperationFailureClass::Io,
        ),
        (
            CubeClDiagnosticCaptureError::EngineState(
                CubeClEngineStateError::ParameterMaterialization(
                    CubeClParameterInitializationError::NonFiniteValue,
                ),
            ),
            OperationFailureClass::NonFinite,
        ),
        (
            CubeClDiagnosticCaptureError::RuntimeEvidenceMismatch,
            OperationFailureClass::Usage,
        ),
        (
            CubeClDiagnosticCaptureError::ConfigurationMismatch,
            OperationFailureClass::Failed,
        ),
    ];
    // When: run prepare on broken requests and map each capture error through capture_failure.
    let no_out = prepare(
        &no_out_req,
        &unauth,
        CubeClRuntimeRoute::CpuDiagnostic,
        None,
    );
    let missing_auth = prepare(&valid_req, &unauth, CubeClRuntimeRoute::CpuDiagnostic, None);
    let (mapped, expected): (Vec<_>, Vec<_>) = capture_cases
        .into_iter()
        .map(|(err, class)| (capture_failure(err).class, class))
        .unzip();
    // Then: missing output is Usage, missing auth is Io, and every capture error maps cleanly.
    assert_eq!(class_of(no_out), Some(OperationFailureClass::Usage));
    assert_eq!(class_of(missing_auth), Some(OperationFailureClass::Io));
    assert_eq!(mapped, expected);
    Ok(())
}
