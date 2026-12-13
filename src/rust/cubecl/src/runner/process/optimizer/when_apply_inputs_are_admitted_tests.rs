//! Host-side CubeCL apply-optimizer input authentication, snapshot lineage joins, and refusals.

use std::error::Error;

use kamerton_configuration::{AdmittedConfiguration, InitializationRecord};
use kamerton_contracts::v1::ProtocolJsonValue;
use kamerton_runner_support::authenticate_memory_inputs;

use super::apply_inputs::{
    self, Input, admit, admit_gradient_evidence, admit_record, is_canonical_decimal,
    require_projected_record,
};
use super::gradient_snapshot::SnapshotKind;
use super::operation_failure::OperationFailureClass;
use super::request_test_support::{
    PROTOCOL, STATE, TENSORPACK, artifact_ref, envelope_request, hip_configuration,
    producer_report_bytes,
};
use super::snapshot_json::{object, string};
use super::snapshot_lineage_test_support::{
    CpuSnapshotArtifacts, build_cpu_snapshot_artifacts, class_of, project_backward_snapshot,
    snap_provenance,
};
use super::update_evidence::{self, StateSide};

const EXEC_SHA: &str = "6666666666666666666666666666666666666666666666666666666666666666";
const AFTER_GEN: &str = "7777777777777777777777777777777777777777777777777777777777777777";
const INIT_CONTRACT: (&str, &str) = ("kamerton:initialization:1.0", "application/json");
const FREEZE: &[u8] = br#"{"frozen_cohort_ordinals":["0"]}"#;

fn build_train_step_report(
    a: &CpuSnapshotArtifacts,
    ts_rec: ProtocolJsonValue,
    before_gen: &str,
) -> Result<Vec<u8>, Box<dyn Error>> {
    let p_ref = artifact_ref("parameters", TENSORPACK, &a.params);
    let i_ref = artifact_ref("input", TENSORPACK, &a.input);
    let t_ref = artifact_ref("target", TENSORPACK, &a.target);
    let g_ref = artifact_ref("gradient_snapshot", TENSORPACK, &a.grad);
    let f_ref = artifact_ref("freeze_selection", PROTOCOL, FREEZE);
    let d_ref = artifact_ref("optimizer_state", STATE, b"d");
    let st_ref = artifact_ref("optimizer_state_tensorpack", TENSORPACK, b"s");
    let l_ref = artifact_ref("neuron_reset_ledger", STATE, b"l");
    let np = artifact_ref("next_parameters", TENSORPACK, b"np");
    let nd = artifact_ref("next_optimizer_state", STATE, b"nd");
    let ns = artifact_ref("next_optimizer_state_tensorpack", TENSORPACK, b"ns");
    let nl = artifact_ref("next_neuron_reset_ledger", STATE, b"nl");
    let ev = update_evidence::project(
        &StateSide {
            artifacts: [&p_ref, &st_ref, &d_ref, &l_ref],
            generation: before_gen,
            update_count: 0,
        },
        &StateSide {
            artifacts: [&np, &ns, &nd, &nl],
            generation: AFTER_GEN,
            update_count: 1,
        },
        &f_ref,
    );
    producer_report_bytes(
        "train-step",
        vec![p_ref, i_ref, t_ref, f_ref, d_ref, st_ref, l_ref],
        vec![g_ref, np, nd, ns, nl],
        snap_provenance(vec![ts_rec], ev, string(a.cfg.configuration_sha256())),
    )
}

fn eval_evidence(
    cfg: &AdmittedConfiguration,
    params: &[u8],
    grad: &[u8],
    report: &[u8],
) -> Result<Option<OperationFailureClass>, Box<dyn Error>> {
    let items = [
        ("parameters", TENSORPACK, params),
        ("gradient_snapshot", TENSORPACK, grad),
        ("gradient_snapshot_report", PROTOCOL, report),
    ];
    let refs = items
        .iter()
        .map(|(r, c, b)| artifact_ref(r, *c, b))
        .collect();
    let req = envelope_request("apply-optimizer", cfg, refs, &[])?;
    let auth = authenticate_memory_inputs(
        &req,
        &items.map(|(r, _, b)| (r, b)),
        &[
            "parameters",
            "gradient_snapshot",
            "gradient_snapshot_report",
        ],
    )
    .map_err(|e| format!("{e:?}"))?;
    Ok(class_of(admit_gradient_evidence(&req, &auth, cfg)))
}

#[test]
fn should_admit_apply_inputs_and_train_step_gradient_evidence_from_complete_producer_reports()
-> Result<(), Box<dyn Error>> {
    // Given: complete apply-optimizer inputs bound to backward and train-step producer reports.
    let a = build_cpu_snapshot_artifacts(true, 0x99)?;
    let p_ref = artifact_ref("parameters", TENSORPACK, &a.params);
    let i_ref = artifact_ref("input", TENSORPACK, &a.input);
    let t_ref = artifact_ref("target", TENSORPACK, &a.target);
    let g_ref = artifact_ref("gradient_snapshot", TENSORPACK, &a.grad);
    let bwd_rec = project_backward_snapshot(
        "backward",
        &a,
        SnapshotKind::Gradient,
        (&a.grad, &g_ref),
        EXEC_SHA,
    )?;
    let ts_rec = project_backward_snapshot(
        "train-step",
        &a,
        SnapshotKind::Gradient,
        (&a.grad, &g_ref),
        EXEC_SHA,
    )?;
    let bwd_report = producer_report_bytes(
        "backward",
        vec![p_ref, i_ref, t_ref],
        vec![g_ref],
        snap_provenance(
            vec![bwd_rec],
            ProtocolJsonValue::Null,
            ProtocolJsonValue::Null,
        ),
    )?;
    let ts_report = build_train_step_report(&a, ts_rec, &a.gen_id)?;
    let init_rec = InitializationRecord::create(
        a.cfg.model_configuration(),
        &a.init_in,
        artifact_ref("initial_parameters", TENSORPACK, &a.params),
        &a.gen_id,
        Some(artifact_ref(
            "initial_optimizer_state_tensorpack",
            TENSORPACK,
            b"opt",
        )),
    )?
    .serialize()?;
    let entries: Vec<(&str, (&str, &str), &[u8])> = vec![
        ("parameters", TENSORPACK, &a.params),
        ("gradient_snapshot", TENSORPACK, &a.grad),
        ("gradient_snapshot_report", PROTOCOL, &bwd_report),
        ("optimizer_state", STATE, b"desc"),
        ("optimizer_state_tensorpack", TENSORPACK, b"opt"),
        ("neuron_reset_ledger", STATE, b"ledg"),
        ("freeze_selection", PROTOCOL, FREEZE),
        ("initialization_record", INIT_CONTRACT, &init_rec),
        ("last_reset_event", PROTOCOL, b"{}"),
    ];
    let refs = entries
        .iter()
        .map(|(r, c, b)| artifact_ref(r, *c, b))
        .collect();
    let pairs: Vec<_> = entries.iter().map(|(r, _, b)| (*r, *b)).collect();
    let roles: Vec<_> = entries.iter().map(|(r, _, _)| *r).collect();
    let req = envelope_request("apply-optimizer", &a.cfg, refs, &[])?;
    let auth = authenticate_memory_inputs(&req, &pairs, &roles).map_err(|e| format!("{e:?}"))?;
    // When: admit complete apply-optimizer inputs, train-step evidence, and canonical decimals.
    let admitted = admit(&req, &auth, &a.cfg).map_err(|e| e.message)?;
    let ts_class = eval_evidence(&a.cfg, &a.params, &a.grad, &ts_report)?;
    // Then: apply inputs, optional reset event, train-step lineage, and decimal bounds validate.
    assert_eq!(admitted.frozen_ordinals, [0]);
    assert_eq!(admitted.evidence.parameter_generation_id.as_ref(), a.gen_id);
    assert_eq!(admitted.last_reset_event, Some(&b"{}"[..]));
    assert_eq!(ts_class, None);
    assert!(is_canonical_decimal("0") && is_canonical_decimal("42"));
    assert!(
        !is_canonical_decimal("") && !is_canonical_decimal("01") && !is_canonical_decimal("1a")
    );
    Ok(())
}

fn build_broken_reports(
    a: &CpuSnapshotArtifacts,
    bwd_rec: &ProtocolJsonValue,
    ts_rec: ProtocolJsonValue,
) -> Result<[Vec<u8>; 5], Box<dyn Error>> {
    let p_ref = artifact_ref("parameters", TENSORPACK, &a.params);
    let i_ref = artifact_ref("input", TENSORPACK, &a.input);
    let t_ref = artifact_ref("target", TENSORPACK, &a.target);
    let g_ref = artifact_ref("gradient_snapshot", TENSORPACK, &a.grad);
    let base = vec![p_ref.clone(), i_ref, t_ref.clone()];
    let out = vec![g_ref];
    Ok([
        producer_report_bytes(
            "backward",
            base.clone(),
            out.clone(),
            snap_provenance(
                vec![bwd_rec.clone()],
                ProtocolJsonValue::Null,
                ProtocolJsonValue::Null,
            ),
        )?,
        producer_report_bytes(
            "backward",
            base.clone(),
            out.clone(),
            snap_provenance(
                vec![bwd_rec.clone()],
                object(vec![("a", string("b"))]),
                ProtocolJsonValue::Null,
            ),
        )?,
        producer_report_bytes(
            "backward",
            base,
            out.clone(),
            snap_provenance(
                vec![bwd_rec.clone(), bwd_rec.clone()],
                ProtocolJsonValue::Null,
                ProtocolJsonValue::Null,
            ),
        )?,
        producer_report_bytes(
            "backward",
            vec![p_ref, artifact_ref("input", TENSORPACK, &a.target), t_ref],
            out,
            snap_provenance(
                vec![bwd_rec.clone()],
                ProtocolJsonValue::Null,
                ProtocolJsonValue::Null,
            ),
        )?,
        build_train_step_report(a, ts_rec, AFTER_GEN)?,
    ])
}

#[test]
fn should_refuse_apply_inputs_when_snapshot_lineage_inventory_or_record_diverges()
-> Result<(), Box<dyn Error>> {
    // Given: single-rule mutations to config, params, provenance, train-step generation, and init record.
    let a = build_cpu_snapshot_artifacts(true, 0x99)?;
    let graph_only = hip_configuration(false, true)?;
    let g_ref = artifact_ref("gradient_snapshot", TENSORPACK, &a.grad);
    let bwd_rec = project_backward_snapshot(
        "backward",
        &a,
        SnapshotKind::Gradient,
        (&a.grad, &g_ref),
        EXEC_SHA,
    )?;
    let ts_rec = project_backward_snapshot(
        "train-step",
        &a,
        SnapshotKind::Gradient,
        (&a.grad, &g_ref),
        EXEC_SHA,
    )?;
    let [bwd_report, dirty_bwd, multi_snap, wrong_src_in, bad_ts] =
        build_broken_reports(&a, &bwd_rec, ts_rec)?;
    let bad_init_ref = artifact_ref("initialization_record", INIT_CONTRACT, b"{");
    // When: evaluate every broken lineage, record projection, and initialization-record case.
    let classes = [
        eval_evidence(&graph_only, &a.params, &a.grad, &bwd_report)?,
        eval_evidence(&a.cfg, &a.input, &a.grad, &bwd_report)?,
        eval_evidence(&a.cfg, &a.params, &a.grad, &dirty_bwd)?,
        eval_evidence(&a.cfg, &a.params, &a.grad, &multi_snap)?,
        eval_evidence(&a.cfg, &a.params, &a.grad, &wrong_src_in)?,
        eval_evidence(&a.cfg, &a.params, &a.grad, &bad_ts)?,
        class_of(require_projected_record(
            &object(vec![]),
            bwd_rec.clone(),
            "backward",
        )),
        class_of(require_projected_record(
            &bwd_rec,
            bwd_rec.clone(),
            "train-step",
        )),
        class_of(admit_record(
            Input {
                bytes: b"{",
                reference: &bad_init_ref,
            },
            &a.cfg,
        )),
        class_of(apply_inputs::require_snapshot_execution(&object(vec![]))),
    ];
    // Then: semantic mismatches map to Usage and malformed provenance/containers map to Io.
    assert_eq!(
        classes,
        [
            Some(OperationFailureClass::Usage),
            Some(OperationFailureClass::Usage),
            Some(OperationFailureClass::Io),
            Some(OperationFailureClass::Usage),
            Some(OperationFailureClass::Usage),
            Some(OperationFailureClass::Usage),
            Some(OperationFailureClass::Io),
            Some(OperationFailureClass::Usage),
            Some(OperationFailureClass::Io),
            Some(OperationFailureClass::Io),
        ]
    );
    Ok(())
}
