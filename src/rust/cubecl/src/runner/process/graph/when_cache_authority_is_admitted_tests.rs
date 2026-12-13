//! Host-side CubeCL activation-cache producer authority joins for backward-from-cache and dump.

use std::error::Error;

use kamerton_configuration::AdmittedConfiguration;
use kamerton_contracts::v1::{ArtifactReference, EngineRequest, ProtocolJsonValue};

use super::apply_inputs::Input;
use super::cache_authority;
use super::gradient_snapshot::{
    GradientSnapshotBinding, SnapshotKind, SnapshotSources, project_record,
};
use super::operation_failure::OperationFailureClass;
use super::request_test_support::{
    PROTOCOL, TENSORPACK, artifact_ref, envelope_request, hip_configuration, hip_producer_identity,
    producer_report_bytes,
};
use super::snapshot_json::{array, content, object, string};
use super::snapshot_lineage_test_support::{class_of, pack_f32, snap_provenance};

const GEN: &str = "1111111111111111111111111111111111111111111111111111111111111111";
const FPRINT: &str = "2222222222222222222222222222222222222222222222222222222222222222";
const EXEC_SHA: &str = "3333333333333333333333333333333333333333333333333333333333333333";
const OTHER_SHA: &str = "4444444444444444444444444444444444444444444444444444444444444444";

fn project_cache(
    fwd_req: &EngineRequest,
    fwd_cfg: &AdmittedConfiguration,
    cache: &[u8],
    cache_ref: &ArtifactReference,
    input_ref: &ArtifactReference,
    producer: ProtocolJsonValue,
) -> Result<ProtocolJsonValue, Box<dyn Error>> {
    Ok(project_record(
        fwd_req,
        fwd_cfg,
        (
            SnapshotKind::ActivationCache,
            GradientSnapshotBinding {
                generation: GEN,
                fingerprint: FPRINT,
                payload: cache,
                artifact: cache_ref,
            },
            SnapshotSources {
                inputs: array([content(input_ref)]),
                target: ProtocolJsonValue::Null,
            },
        ),
        producer,
    )
    .map_err(|e| e.message)?)
}

fn build_broken_cache_reports(
    fwd_cfg: &AdmittedConfiguration,
    params_ref: &ArtifactReference,
    input: &[u8],
    cache: &[u8],
    producer: &ProtocolJsonValue,
) -> Result<[Vec<u8>; 5], Box<dyn Error>> {
    let input_ref = artifact_ref("input", TENSORPACK, input);
    let cache_ref = artifact_ref("activation_cache", TENSORPACK, cache);
    let other_input = pack_f32("input", &[0.75])?;
    let fwd_req = envelope_request(
        "forward",
        fwd_cfg,
        vec![params_ref.clone(), input_ref.clone()],
        &[("activation_cache", TENSORPACK)],
    )?;
    let rec = project_cache(
        &fwd_req,
        fwd_cfg,
        cache,
        &cache_ref,
        &input_ref,
        producer.clone(),
    )?;
    let bad_rec = project_cache(
        &fwd_req,
        fwd_cfg,
        cache,
        &cache_ref,
        &artifact_ref("input", PROTOCOL, input),
        producer.clone(),
    )?;
    let base_in = vec![params_ref.clone(), input_ref];
    let outs = vec![cache_ref];
    let null = ProtocolJsonValue::Null;
    Ok([
        producer_report_bytes(
            "forward",
            base_in.clone(),
            outs.clone(),
            snap_provenance(vec![rec.clone()], null.clone(), null.clone()),
        )?,
        producer_report_bytes(
            "forward",
            base_in.clone(),
            outs.clone(),
            snap_provenance(vec![rec.clone(), rec.clone()], null.clone(), null.clone()),
        )?,
        producer_report_bytes(
            "forward",
            base_in.clone(),
            outs.clone(),
            snap_provenance(
                vec![rec.clone()],
                object(vec![("k", string("v"))]),
                null.clone(),
            ),
        )?,
        producer_report_bytes(
            "forward",
            vec![
                params_ref.clone(),
                artifact_ref("input", TENSORPACK, &other_input),
            ],
            outs.clone(),
            snap_provenance(vec![rec], null.clone(), null.clone()),
        )?,
        producer_report_bytes(
            "forward",
            base_in,
            outs,
            snap_provenance(vec![bad_rec], null.clone(), null),
        )?,
    ])
}

#[test]
fn should_admit_complete_forward_cache_authority_for_backward_from_cache_and_dump_activations()
-> Result<(), Box<dyn Error>> {
    // Given: one forward producer report carrying a projected activation_cache_v1 snapshot.
    let fwd_cfg = hip_configuration(false, true)?;
    let dump_cfg = hip_configuration(false, false)?;
    let producer = hip_producer_identity(EXEC_SHA)?;
    let params = pack_f32("p", &[1.0])?;
    let input = pack_f32("input", &[0.5])?;
    let cache = pack_f32("cache_tensor", &[0.25])?;
    let params_ref = artifact_ref("parameters", TENSORPACK, &params);
    let input_ref = artifact_ref("input", TENSORPACK, &input);
    let cache_ref = artifact_ref("activation_cache", TENSORPACK, &cache);
    let fwd_req = envelope_request(
        "forward",
        &fwd_cfg,
        vec![params_ref.clone(), input_ref.clone()],
        &[("activation_cache", TENSORPACK)],
    )?;
    let record = project_cache(
        &fwd_req,
        &fwd_cfg,
        &cache,
        &cache_ref,
        &input_ref,
        producer.clone(),
    )?;
    let report = producer_report_bytes(
        "forward",
        vec![params_ref.clone(), input_ref],
        vec![cache_ref.clone()],
        snap_provenance(
            vec![record],
            ProtocolJsonValue::Null,
            ProtocolJsonValue::Null,
        ),
    )?;
    let bfc_req = envelope_request(
        "backward-from-cache",
        &fwd_cfg,
        vec![params_ref, cache_ref.clone()],
        &[],
    )?;
    let dump_req = envelope_request("dump-activations", &dump_cfg, vec![cache_ref.clone()], &[])?;
    let cache_in = Input {
        bytes: &cache,
        reference: &cache_ref,
    };
    // When: admit the same forward report under backward-from-cache and null-workload dump.
    let bfc = cache_authority::admit(&bfc_req, &fwd_cfg, &report, cache_in, &producer)
        .map_err(|e| e.message)?;
    let dump = cache_authority::admit(&dump_req, &dump_cfg, &report, cache_in, &producer)
        .map_err(|e| e.message)?;
    // Then: both succeed and dump preserves the original forward configuration_sha256.
    assert_eq!(bfc.parameter_generation_id.as_ref(), GEN);
    assert_eq!(
        bfc.configuration_sha256.as_ref(),
        fwd_cfg.configuration_sha256()
    );
    assert_eq!(
        dump.configuration_sha256.as_ref(),
        fwd_cfg.configuration_sha256()
    );
    assert_ne!(
        dump_cfg.configuration_sha256(),
        fwd_cfg.configuration_sha256()
    );
    Ok(())
}

#[test]
fn should_refuse_cache_with_foreign_producer_unrelated_provenance_or_mismatched_inputs()
-> Result<(), Box<dyn Error>> {
    // Given: one valid forward cache report plus single-rule mutations to producer, config, and inputs.
    let fwd_cfg = hip_configuration(false, true)?;
    let opt_cfg = hip_configuration(true, true)?;
    let producer = hip_producer_identity(EXEC_SHA)?;
    let other_producer = hip_producer_identity(OTHER_SHA)?;
    let params = pack_f32("p", &[1.0])?;
    let other_params = pack_f32("p", &[2.0])?;
    let input = pack_f32("input", &[0.5])?;
    let cache = pack_f32("cache_tensor", &[0.25])?;
    let params_ref = artifact_ref("parameters", TENSORPACK, &params);
    let cache_ref = artifact_ref("activation_cache", TENSORPACK, &cache);
    let [good, dup, dirty, wrong_in, bad_contract] =
        build_broken_cache_reports(&fwd_cfg, &params_ref, &input, &cache, &producer)?;
    let bfc_req = envelope_request(
        "backward-from-cache",
        &fwd_cfg,
        vec![params_ref, cache_ref.clone()],
        &[],
    )?;
    let wrong_p_req = envelope_request(
        "backward-from-cache",
        &fwd_cfg,
        vec![
            artifact_ref("parameters", TENSORPACK, &other_params),
            cache_ref.clone(),
        ],
        &[],
    )?;
    let cache_in = Input {
        bytes: &cache,
        reference: &cache_ref,
    };
    let check =
        |req: &EngineRequest, cfg: &AdmittedConfiguration, rep: &[u8], prod: &ProtocolJsonValue| {
            class_of(cache_authority::admit(req, cfg, rep, cache_in, prod))
        };
    // When: admit each single-rule violation against backward-from-cache.
    let classes = [
        check(&bfc_req, &fwd_cfg, &good, &other_producer),
        check(&bfc_req, &opt_cfg, &good, &producer),
        check(&wrong_p_req, &fwd_cfg, &good, &producer),
        check(&bfc_req, &fwd_cfg, &dup, &producer),
        check(&bfc_req, &fwd_cfg, &dirty, &producer),
        check(&bfc_req, &fwd_cfg, &wrong_in, &producer),
        check(&bfc_req, &fwd_cfg, &bad_contract, &producer),
    ];
    // Then: semantic mismatches classify as Usage and malformed provenance/contracts classify as Io.
    assert_eq!(
        classes,
        [
            Some(OperationFailureClass::Usage),
            Some(OperationFailureClass::Usage),
            Some(OperationFailureClass::Usage),
            Some(OperationFailureClass::Usage),
            Some(OperationFailureClass::Io),
            Some(OperationFailureClass::Usage),
            Some(OperationFailureClass::Io),
        ]
    );
    Ok(())
}
