//! Shared CPU snapshot-lineage fixtures for CubeCL apply-optimizer and inspection host tests.

use std::error::Error;

use cubecl::cpu::CpuDevice;
use kamerton_configuration::{AdmittedConfiguration, AuthenticatedInitializationInput};
use kamerton_contracts::v1::{ArtifactReference, ElementDataType, ProtocolJsonValue, TensorShape};
use kamerton_tensorpack::{TensorName, TensorRecord, encode_tensorpack};

use super::gradient_snapshot::{
    GradientSnapshotBinding, SnapshotKind, SnapshotSources, project_record,
};
use super::operation_failure::{OperationFailure, OperationFailureClass};
use super::request_test_support::{
    TENSORPACK, artifact_ref, envelope_request, hip_configuration, hip_producer_identity,
};
use super::snapshot_json::{array, content, object};

/// One CPU-generated parameter/gradient fixture bound to a HIP fp32 configuration.
pub(super) struct CpuSnapshotArtifacts {
    pub(super) cfg: AdmittedConfiguration,
    pub(super) init_in: AuthenticatedInitializationInput,
    pub(super) params: Vec<u8>,
    pub(super) input: Vec<u8>,
    pub(super) target: Vec<u8>,
    pub(super) grad: Vec<u8>,
    pub(super) gen_id: String,
    pub(super) fprint: String,
}

pub(super) fn class_of<T>(res: Result<T, OperationFailure>) -> Option<OperationFailureClass> {
    res.err().map(|e| e.class)
}

pub(super) fn pack_f32(name: &str, values: &[f32]) -> Result<Vec<u8>, Box<dyn Error>> {
    let payload = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    Ok(encode_tensorpack(vec![TensorRecord::new(
        TensorName::parse(name)?,
        ElementDataType::Binary32,
        vec![1, values.len() as u64],
        payload,
    )?])?)
}

pub(super) fn snap_provenance(
    snapshots: Vec<ProtocolJsonValue>,
    update_ev: ProtocolJsonValue,
    source_cfg: ProtocolJsonValue,
) -> ProtocolJsonValue {
    object(vec![
        ("selftest", ProtocolJsonValue::Null),
        ("snapshots", ProtocolJsonValue::Array(snapshots.into())),
        ("source_state_configuration_sha256", source_cfg),
        ("train_steps", array([])),
        ("update_evidence", update_ev),
    ])
}

pub(super) fn build_cpu_snapshot_artifacts(
    with_optimizer: bool,
    seed: u64,
) -> Result<CpuSnapshotArtifacts, Box<dyn Error>> {
    let init_cfg = hip_configuration(with_optimizer, false)?;
    let cfg = hip_configuration(with_optimizer, true)?;
    let device = cubecl::Device::Cpu(CpuDevice);
    let init_in = crate::engine::test_support::initialization_input(seed)?;
    let mut engine = crate::initialize(&device, &init_cfg, &init_in)?;
    let dump = crate::dump_state(&engine)?;
    let params = dump.bytes().to_vec();
    let gen_id = engine.parameter_generation_id().as_str().to_owned();
    let fprint = dump.artifact().parameter_fingerprint().as_str().to_owned();
    let input = pack_f32("input", &[0.5])?;
    let target = pack_f32("target", &[0.25])?;
    let shape = TensorShape::new(&[1, 1])?;
    let workload = *cfg.workload_configuration().ok_or("workload absent")?;
    let fwd = crate::forward(&mut engine, workload, &shape, &[0.5], "lineage-batch")?;
    let bwd = crate::backward(
        &mut engine,
        &fwd,
        &crate::CubeClGraphTarget::MeanSquaredError {
            shape: &shape,
            values: &[0.25],
        },
        "lineage-batch",
    )?;
    let product =
        super::graph_tensors::BackwardProduct::from_result(&engine, &bwd).map_err(|e| e.message)?;
    let grad = encode_tensorpack(product.gradients)?;
    Ok(CpuSnapshotArtifacts {
        cfg,
        init_in,
        params,
        input,
        target,
        grad,
        gen_id,
        fprint,
    })
}

pub(super) fn project_backward_snapshot(
    verb: &str,
    artifacts: &CpuSnapshotArtifacts,
    kind: SnapshotKind,
    (payload, artifact): (&[u8], &ArtifactReference),
    exec_sha: &str,
) -> Result<ProtocolJsonValue, Box<dyn Error>> {
    let i_ref = artifact_ref("input", TENSORPACK, &artifacts.input);
    let t_ref = artifact_ref("target", TENSORPACK, &artifacts.target);
    let req = envelope_request(
        verb,
        &artifacts.cfg,
        vec![
            artifact_ref("parameters", TENSORPACK, &artifacts.params),
            i_ref.clone(),
            t_ref.clone(),
        ],
        &[],
    )?;
    let producer = hip_producer_identity(exec_sha)?;
    Ok(project_record(
        &req,
        &artifacts.cfg,
        (
            kind,
            GradientSnapshotBinding {
                generation: &artifacts.gen_id,
                fingerprint: &artifacts.fprint,
                payload,
                artifact,
            },
            SnapshotSources {
                inputs: array([content(&i_ref)]),
                target: content(&t_ref),
            },
        ),
        producer,
    )
    .map_err(|e| e.message)?)
}
