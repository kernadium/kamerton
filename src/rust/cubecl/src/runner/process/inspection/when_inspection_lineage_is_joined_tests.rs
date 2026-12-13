//! Host-side CubeCL inspection capture adoption and paired backward-sibling snapshot validation.

use std::error::Error;

use kamerton_configuration::AdmittedConfiguration;
use kamerton_contracts::v1::{ElementDataType, ProtocolJsonValue};
use kamerton_cryptography::sha256_hex;
use kamerton_runner_support::authenticate_memory_inputs;
use kamerton_tensorpack::encode_tensorpack;

use super::gradient_snapshot::SnapshotKind;
use super::inspect_capture;
use super::inspect_snapshot_neighbors;
use super::inspection_capture_test_support as fixture;
use super::operation_failure::{OperationFailure, OperationFailureClass};
use super::producer_bindings::backward_snapshot_evidence;
use super::producer_report::ProducerReport;
use super::request_test_support::{
    PROTOCOL, TENSORPACK, artifact_ref, envelope_request, hip_configuration, producer_report_bytes,
};
use super::snapshot_json::{object, string};
use super::snapshot_lineage_test_support::{
    CpuSnapshotArtifacts, build_cpu_snapshot_artifacts, class_of, pack_f32,
    project_backward_snapshot, snap_provenance,
};
use crate::runner::diagnostic_snapshot::OrdinaryEngineSnapshot;

const EXEC_SHA: &str = "5555555555555555555555555555555555555555555555555555555555555555";
const SELECTION_ALL: &[u8] = br#"{"signal_groups":["gated_activation_gradients","layer_activation_gradients","output_gradient","per_sample_losses"]}"#;

struct PairedFixture {
    a: CpuSnapshotArtifacts,
    cache: Vec<u8>,
    capture: Vec<u8>,
    grad_rec: ProtocolJsonValue,
    cap_rec: ProtocolJsonValue,
    report: Vec<u8>,
}

fn build_paired_fixture() -> Result<PairedFixture, Box<dyn Error>> {
    let a = build_cpu_snapshot_artifacts(false, 0x42)?;
    let cache = pack_f32("cache", &[1.0])?;
    let input_sha = sha256_hex(&a.input);
    let raw_recs = fixture::records(&a.cfg, &a.gen_id, &sha256_hex(&cache), 15)?;
    let cap_recs = fixture::replace(
        &raw_recs,
        "metadata.batch_identity",
        ElementDataType::Unsigned8,
        &[input_sha.len() as u64],
        input_sha.as_bytes(),
    )?;
    let capture = encode_tensorpack(cap_recs)?;
    let g_ref = artifact_ref("gradient_snapshot", TENSORPACK, &a.grad);
    let cap_ref = artifact_ref("diagnostic_capture", TENSORPACK, &capture);
    let grad_rec = project_backward_snapshot(
        "backward-from-cache",
        &a,
        SnapshotKind::Gradient,
        (&a.grad, &g_ref),
        EXEC_SHA,
    )?;
    let cap_rec = project_backward_snapshot(
        "backward-from-cache",
        &a,
        SnapshotKind::DiagnosticCapture,
        (&capture, &cap_ref),
        EXEC_SHA,
    )?;
    let report = producer_report_bytes(
        "backward-from-cache",
        vec![
            artifact_ref("parameters", TENSORPACK, &a.params),
            artifact_ref("activation_cache", TENSORPACK, &cache),
            artifact_ref("target", TENSORPACK, &a.target),
            artifact_ref("diagnostic_capture_selection", PROTOCOL, SELECTION_ALL),
        ],
        vec![g_ref, cap_ref],
        snap_provenance(
            vec![grad_rec.clone(), cap_rec.clone()],
            ProtocolJsonValue::Null,
            ProtocolJsonValue::Null,
        ),
    )?;
    Ok(PairedFixture {
        a,
        cache,
        capture,
        grad_rec,
        cap_rec,
        report,
    })
}

fn run_adopt(
    cfg: &AdmittedConfiguration,
    params: &[u8],
    capture: Option<&[u8]>,
    report: Option<&[u8]>,
) -> Result<Result<(), OperationFailure>, Box<dyn Error>> {
    let mut snap =
        OrdinaryEngineSnapshot::capture(cfg, (params, params.len() as u64, &sha256_hex(params)))?;
    let mut entries = vec![("parameters", params)];
    let mut refs = vec![artifact_ref("parameters", TENSORPACK, params)];
    if let Some(cap) = capture {
        entries.push(("diagnostic_capture", cap));
        refs.push(artifact_ref("diagnostic_capture", TENSORPACK, cap));
    }
    if let Some(rep) = report {
        entries.push(("diagnostic_capture_report", rep));
        refs.push(artifact_ref("diagnostic_capture_report", PROTOCOL, rep));
    }
    let req = envelope_request("inspect", cfg, refs, &[])?;
    let roles: Vec<_> = entries.iter().map(|(r, _)| *r).collect();
    let auth = authenticate_memory_inputs(&req, &entries, &roles).map_err(|e| format!("{e:?}"))?;
    Ok(inspect_capture::adopt(&req, &auth, cfg, &mut snap))
}

#[test]
fn should_adopt_bound_diagnostic_capture_and_refuse_tampered_selection_or_cache_digest()
-> Result<(), Box<dyn Error>> {
    // Given: one valid paired backward-from-cache report plus bad selection and cache variants.
    let f = build_paired_fixture()?;
    let opt_cfg = hip_configuration(true, true)?;
    let p_ref = artifact_ref("parameters", TENSORPACK, &f.a.params);
    let t_ref = artifact_ref("target", TENSORPACK, &f.a.target);
    let outs = vec![
        artifact_ref("gradient_snapshot", TENSORPACK, &f.a.grad),
        artifact_ref("diagnostic_capture", TENSORPACK, &f.capture),
    ];
    let prov = snap_provenance(
        vec![f.grad_rec.clone(), f.cap_rec.clone()],
        ProtocolJsonValue::Null,
        ProtocolJsonValue::Null,
    );
    let bad_sel_report = producer_report_bytes(
        "backward-from-cache",
        vec![
            p_ref.clone(),
            artifact_ref("activation_cache", TENSORPACK, &f.cache),
            t_ref.clone(),
            artifact_ref(
                "diagnostic_capture_selection",
                PROTOCOL,
                br#"{"signal_groups":["output_gradient"]}"#,
            ),
        ],
        outs.clone(),
        prov.clone(),
    )?;
    let no_cache_report = producer_report_bytes(
        "backward-from-cache",
        vec![
            p_ref.clone(),
            t_ref.clone(),
            artifact_ref("diagnostic_capture_selection", PROTOCOL, SELECTION_ALL),
        ],
        outs.clone(),
        prov.clone(),
    )?;
    let bad_cache_report = producer_report_bytes(
        "backward-from-cache",
        vec![
            p_ref,
            artifact_ref("activation_cache", TENSORPACK, &f.a.input),
            t_ref,
            artifact_ref("diagnostic_capture_selection", PROTOCOL, SELECTION_ALL),
        ],
        outs,
        prov,
    )?;
    // When: adopt absent capture, valid paired capture, wrong config, bad selection, and bad cache.
    let absent = run_adopt(&f.a.cfg, &f.a.params, None, None)?;
    let valid = run_adopt(&f.a.cfg, &f.a.params, Some(&f.capture), Some(&f.report))?;
    let wrong_cfg = run_adopt(&opt_cfg, &f.a.params, Some(&f.capture), Some(&f.report))?;
    let bad_sel = run_adopt(
        &f.a.cfg,
        &f.a.params,
        Some(&f.capture),
        Some(&bad_sel_report),
    )?;
    let no_cache = run_adopt(
        &f.a.cfg,
        &f.a.params,
        Some(&f.capture),
        Some(&no_cache_report),
    )?;
    let bad_cache = run_adopt(
        &f.a.cfg,
        &f.a.params,
        Some(&f.capture),
        Some(&bad_cache_report),
    )?;
    // Then: absent/valid succeed, selection mismatch is Io, and config/cache mismatches are Usage.
    assert!(absent.is_ok() && valid.is_ok());
    assert_eq!(class_of(wrong_cfg), Some(OperationFailureClass::Usage));
    assert_eq!(class_of(bad_sel), Some(OperationFailureClass::Io));
    assert_eq!(class_of(no_cache), Some(OperationFailureClass::Usage));
    assert_eq!(class_of(bad_cache), Some(OperationFailureClass::Usage));
    Ok(())
}

fn replace_field(
    base: &ProtocolJsonValue,
    key: &str,
    replacement: ProtocolJsonValue,
) -> ProtocolJsonValue {
    let mut copy = base.clone();
    if let ProtocolJsonValue::Object(fields) = &mut copy {
        for (k, v) in fields.iter_mut() {
            if k.as_ref() == key {
                *v = replacement;
                break;
            }
        }
    }
    copy
}

#[test]
fn should_refuse_foreign_duplicate_unclosed_or_mismatched_backward_sibling_snapshots()
-> Result<(), Box<dyn Error>> {
    // Given: decoded paired report + capture evidence and mutated sibling snapshot slices.
    let f = build_paired_fixture()?;
    let report = ProducerReport::decode(&f.report).map_err(|e| format!("{e:?}"))?;
    let cap_ref = artifact_ref("diagnostic_capture", TENSORPACK, &f.capture);
    let ev = backward_snapshot_evidence(
        &report,
        &cap_ref,
        "diagnostic_capture_v1",
        "diagnostic_capture",
    )
    .map_err(|e| format!("{e:?}"))?;
    let bad_type = replace_field(
        &f.grad_rec,
        "snapshot_identity",
        object(vec![
            ("producer_verb", string("backward-from-cache")),
            ("phase", string("backward")),
            ("type", string("activation_cache_v1")),
            ("payload_artifact_name", string("activation_cache")),
        ]),
    );
    let bad_cfg = replace_field(&f.grad_rec, "configuration_sha256", string("0".repeat(64)));
    let unclosed = object(vec![(
        "snapshot_identity",
        f.grad_rec
            .object_member("snapshot_identity")
            .ok_or("id")?
            .clone(),
    )]);
    let check = |snaps: &[ProtocolJsonValue]| {
        class_of(inspect_snapshot_neighbors::validate(&report, &ev, snaps))
    };
    // When: validate empty, >2, duplicate, foreign-type, divergent-identity, and unclosed siblings.
    let classes = [
        check(&[]),
        check(&[f.grad_rec.clone(), f.cap_rec.clone(), f.cap_rec.clone()]),
        check(&[f.cap_rec.clone(), f.cap_rec.clone()]),
        check(&[bad_type, f.cap_rec.clone()]),
        check(&[bad_cfg, f.cap_rec.clone()]),
        check(&[unclosed, f.cap_rec]),
    ];
    // Then: semantic sibling violations classify as Usage and non-closed records classify as Io.
    assert_eq!(
        classes,
        [
            Some(OperationFailureClass::Usage),
            Some(OperationFailureClass::Usage),
            Some(OperationFailureClass::Usage),
            Some(OperationFailureClass::Usage),
            Some(OperationFailureClass::Usage),
            Some(OperationFailureClass::Io),
        ]
    );
    Ok(())
}
