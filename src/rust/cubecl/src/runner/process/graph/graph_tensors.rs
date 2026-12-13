//! Exact graph-operation TensorPack inventories over the shared codec.
//!
//! Every source role holds exactly one tensor whose name, dtype and shape follow from the admitted
//! configuration; any other container content is caller semantics, never silently adapted.

use kamerton_configuration::{AdmittedConfiguration, LossIdentity, NumericDataType};
use kamerton_contracts::v1::{
    ArtifactReference, ElementDataType, EngineRequest, ProtocolJsonValue, TensorShape,
};
use kamerton_tensorpack::{
    TensorName, TensorPackResourceBudget, TensorRecord, decode_tensorpack, encode_tensorpack,
};

use crate::CubeClGraphTarget;

use super::artifact_authentication::AuthenticatedInputs;
use super::operation_failure::OperationFailure;
use super::snapshot_json::{array, object};
use super::verb_publication::{self, PreparedOutcome};

/// One decoded host tensor in canonical row-major order.
pub(super) struct HostTensor<Element> {
    pub(super) shape: TensorShape,
    pub(super) values: Vec<Element>,
}

/// One configuration-typed decoded target.
pub(super) enum TargetTensor {
    MeanSquaredError(HostTensor<f32>),
    SoftmaxCrossEntropy(HostTensor<u32>),
}

impl TargetTensor {
    pub(super) fn view(&self) -> CubeClGraphTarget<'_> {
        match self {
            Self::MeanSquaredError(tensor) => CubeClGraphTarget::MeanSquaredError {
                shape: &tensor.shape,
                values: &tensor.values,
            },
            Self::SoftmaxCrossEntropy(tensor) => CubeClGraphTarget::SoftmaxCrossEntropy {
                shape: &tensor.shape,
                class_index: &tensor.values,
            },
        }
    }
}

/// The authenticated parameter artifact exactly as the request declares it.
pub(super) struct ParameterSource<'input> {
    pub(super) bytes: &'input [u8],
    pub(super) byte_count: u64,
    pub(super) sha256: &'input str,
}

/// Every decoded graph source of one forward or backward request.
pub(super) struct GraphSources<'input> {
    pub(super) parameters: ParameterSource<'input>,
    pub(super) input: HostTensor<f32>,
    pub(super) target: Option<TargetTensor>,
    /// The execution-lifecycle batch identity: the authenticated input artifact digest.
    pub(super) batch_identity: &'input str,
}

/// Decodes the parameter, input and optional target roles against the admitted configuration.
pub(super) fn sources<'input>(
    request: &'input EngineRequest,
    authenticated: &'input AuthenticatedInputs,
    configuration: &AdmittedConfiguration,
    with_target: bool,
) -> Result<GraphSources<'input>, OperationFailure> {
    let parameters = declared(request, "parameters")?;
    let batch = step_batch(
        request,
        authenticated,
        configuration,
        ("input", with_target.then_some("target")),
    )?;
    let parameter_bytes = bytes(authenticated, "parameters")?;
    let byte_count: u64 = parameters
        .byte_count()
        .parse()
        .map_err(OperationFailure::usage)?;
    Ok(GraphSources {
        parameters: ParameterSource {
            bytes: parameter_bytes,
            byte_count,
            sha256: parameters.sha256(),
        },
        input: batch.input,
        target: batch.target,
        batch_identity: batch.batch_identity,
    })
}

/// One batch: its input, its optional target and its execution-lifecycle identity.
pub(super) struct StepBatch<'input> {
    pub(super) input: HostTensor<f32>,
    pub(super) target: Option<TargetTensor>,
    /// The authenticated input artifact digest.
    pub(super) batch_identity: &'input str,
}

/// One train batch: its input, its required target, and its execution-lifecycle identity.
pub(super) struct RequiredStepBatch<'input> {
    pub(super) input: HostTensor<f32>,
    pub(super) target: TargetTensor,
    /// The authenticated input artifact digest.
    pub(super) batch_identity: &'input str,
}

/// Decodes one train step pair whose input and target roles are both required.
pub(super) fn train_step_batch<'input>(
    request: &'input EngineRequest,
    authenticated: &'input AuthenticatedInputs,
    configuration: &AdmittedConfiguration,
    (input_role, target_role): (&str, &str),
) -> Result<RequiredStepBatch<'input>, OperationFailure> {
    let (input, batch_identity) =
        decode_input_batch(request, authenticated, configuration, input_role)?;
    let target = target_tensor(request, authenticated, configuration, target_role)?;
    Ok(RequiredStepBatch {
        input,
        target,
        batch_identity,
    })
}

/// Decodes the batch whose input and optional target are the roles `input_role` and
/// `target_role` (`input`/`target`, or one train step's `step_NNNNNNNN_input`/`_target`); each
/// holds one tensor named `input` or `target`.
pub(super) fn step_batch<'input>(
    request: &'input EngineRequest,
    authenticated: &'input AuthenticatedInputs,
    configuration: &AdmittedConfiguration,
    (input_role, target_role): (&str, Option<&str>),
) -> Result<StepBatch<'input>, OperationFailure> {
    let (input, batch_identity) =
        decode_input_batch(request, authenticated, configuration, input_role)?;
    let target = target_role
        .map(|role| target_tensor(request, authenticated, configuration, role))
        .transpose()?;
    Ok(StepBatch {
        input,
        target,
        batch_identity,
    })
}

fn decode_input_batch<'input>(
    request: &'input EngineRequest,
    authenticated: &'input AuthenticatedInputs,
    configuration: &AdmittedConfiguration,
    input_role: &str,
) -> Result<(HostTensor<f32>, &'input str), OperationFailure> {
    let workload = configuration
        .workload_configuration()
        .ok_or_else(|| OperationFailure::usage("graph operation requires a nonnull workload"))?;
    let model = configuration.model_configuration();
    let batch = extent(workload.batch_size())?;
    let input = binary32(record(
        request,
        authenticated,
        (input_role, "input"),
        &[batch, extent(model.input_width())?],
        ElementDataType::Binary32,
    )?)?;
    let batch_identity = declared(request, input_role)?.sha256();
    Ok((input, batch_identity))
}

/// Decodes the target of `role` for the configured workload and loss.
pub(super) fn target_tensor(
    request: &EngineRequest,
    authenticated: &AuthenticatedInputs,
    configuration: &AdmittedConfiguration,
    role: &str,
) -> Result<TargetTensor, OperationFailure> {
    let workload = configuration
        .workload_configuration()
        .ok_or_else(|| OperationFailure::usage("graph operation requires a nonnull workload"))?;
    let batch = extent(workload.batch_size())?;
    let target_shape = match workload.loss_identity() {
        Some(LossIdentity::MeanSquaredError) => vec![
            batch,
            extent(configuration.model_configuration().output_width())?,
        ],
        Some(LossIdentity::SoftmaxCrossEntropy) => vec![batch],
        None => return Err(OperationFailure::usage("target has no configured loss")),
    };
    target(
        (request, authenticated),
        role,
        workload.loss_identity(),
        &target_shape,
    )
}

fn target(
    (request, authenticated): (&EngineRequest, &AuthenticatedInputs),
    role: &str,
    loss: Option<LossIdentity>,
    shape: &[u64],
) -> Result<TargetTensor, OperationFailure> {
    let role = (role, "target");
    if loss == Some(LossIdentity::SoftmaxCrossEntropy) {
        let record = record(
            request,
            authenticated,
            role,
            shape,
            ElementDataType::Unsigned32,
        )?;
        let values = words(&record).map(u32::from_le_bytes).collect();
        return Ok(TargetTensor::SoftmaxCrossEntropy(HostTensor::<u32> {
            shape: record.shape().clone(),
            values,
        }));
    }
    let record = record(
        request,
        authenticated,
        role,
        shape,
        ElementDataType::Binary32,
    )?;
    Ok(TargetTensor::MeanSquaredError(binary32(record)?))
}

/// Returns the declared input artifact for `role`.
pub(super) fn declared<'request>(
    request: &'request EngineRequest,
    role: &str,
) -> Result<&'request ArtifactReference, OperationFailure> {
    request
        .inputs()
        .iter()
        .find(|artifact| artifact.name() == role)
        .ok_or_else(|| OperationFailure::usage("required graph input role is absent"))
}

fn bytes<'input>(
    authenticated: &'input AuthenticatedInputs,
    role: &str,
) -> Result<&'input [u8], OperationFailure> {
    authenticated
        .bytes(role)
        .ok_or_else(|| OperationFailure::io("authenticated graph input is absent"))
}

fn extent(value: i32) -> Result<u64, OperationFailure> {
    u64::try_from(value).map_err(OperationFailure::usage)
}

/// Decodes the one tensor of `role` and requires its exact name, dtype and shape.
fn record(
    request: &EngineRequest,
    authenticated: &AuthenticatedInputs,
    (role, tensor_name): (&str, &str),
    shape: &[u64],
    dtype: ElementDataType,
) -> Result<TensorRecord, OperationFailure> {
    let bytes = bytes(authenticated, role)?;
    let byte_count = u64::try_from(bytes.len()).map_err(OperationFailure::io)?;
    let budget = TensorPackResourceBudget::new(
        byte_count,
        u32::try_from(bytes.len()).unwrap_or(u32::MAX),
        byte_count,
    );
    let mut records = decode_tensorpack(bytes, declared(request, role)?.sha256(), budget)
        .map_err(OperationFailure::io)?;
    let record = records
        .pop()
        .filter(|_| records.is_empty())
        .ok_or_else(|| OperationFailure::usage("graph source must contain exactly one tensor"))?;
    if record.name().as_str() != tensor_name
        || record.dimensions() != shape
        || record.data_type() != dtype
    {
        return Err(OperationFailure::usage(
            "graph source tensor name, dtype or shape differs",
        ));
    }
    Ok(record)
}

fn words(record: &TensorRecord) -> impl Iterator<Item = [u8; 4]> + '_ {
    record.payload().as_chunks::<4>().0.iter().copied()
}

fn binary32(record: TensorRecord) -> Result<HostTensor<f32>, OperationFailure> {
    Ok(HostTensor {
        values: words(&record).map(f32::from_le_bytes).collect(),
        shape: record.shape().clone(),
    })
}

/// Returns one little-endian fp32 record named `name`.
pub(super) fn binary32_record(
    name: &str,
    shape: &TensorShape,
    values: &[f32],
) -> Result<TensorRecord, OperationFailure> {
    TensorRecord::new(
        TensorName::parse(name).map_err(OperationFailure::failed)?,
        ElementDataType::Binary32,
        shape.dimensions().to_vec(),
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect(),
    )
    .map_err(OperationFailure::failed)
}

/// Returns whether the admitted execution stores graph activations as bf16.
pub(super) fn stores_bfloat16(configuration: &AdmittedConfiguration) -> bool {
    let execution = configuration.execution_configuration();
    execution.compute_data_type() == NumericDataType::Bfloat16
        && execution.storage_data_type() == NumericDataType::Bfloat16
}

/// Returns one activation or activation-gradient record in its stored dtype.
///
/// A bf16 store publishes its exact encodings; each value must already be a widened bf16 value.
pub(super) fn activation_record(
    name: &str,
    shape: &TensorShape,
    values: &[f32],
    bfloat16: bool,
) -> Result<TensorRecord, OperationFailure> {
    if !bfloat16 {
        return binary32_record(name, shape, values);
    }
    let mut payload = Vec::with_capacity(values.len() * 2);
    for value in values {
        let bits = value.to_bits();
        if bits & 0xFFFF != 0 {
            return Err(OperationFailure::failed(
                "published bf16 activation is not an exact bf16 value",
            ));
        }
        payload.extend_from_slice(
            &u16::try_from(bits >> 16)
                .map_err(OperationFailure::failed)?
                .to_le_bytes(),
        );
    }
    TensorRecord::new(
        TensorName::parse(name).map_err(OperationFailure::failed)?,
        ElementDataType::BFloat16,
        shape.dimensions().to_vec(),
        payload,
    )
    .map_err(OperationFailure::failed)
}

/// Encodes complete records as one canonical TensorPack.
pub(super) fn pack(records: Vec<TensorRecord>) -> Result<Vec<u8>, OperationFailure> {
    encode_tensorpack(records).map_err(OperationFailure::failed)
}

/// Returns the rank-zero fp32 `loss` record.
pub(super) fn loss_record(loss: f32) -> Result<TensorRecord, OperationFailure> {
    binary32_record(
        "loss",
        &TensorShape::new(&[]).map_err(OperationFailure::failed)?,
        &[loss],
    )
}

/// One reverse's published payloads: the backward output (input gradient and loss) and the
/// gradient snapshot, with the snapshot's declared output reference.
pub(super) struct ReverseOutputs {
    pub(super) backward_output: Vec<u8>,
    pub(super) gradient_snapshot: Vec<u8>,
    pub(super) snapshot_artifact: ArtifactReference,
}

/// Packs one reverse's backward output and gradient snapshot and binds the snapshot to its
/// declared output.
pub(super) fn reverse_outputs(
    request: &EngineRequest,
    configuration: &AdmittedConfiguration,
    (input_gradient, loss): (&HostTensor<f32>, f32),
    gradients: Vec<TensorRecord>,
) -> Result<ReverseOutputs, OperationFailure> {
    let backward_output = pack(vec![
        activation_record(
            "input_gradient",
            &input_gradient.shape,
            &input_gradient.values,
            stores_bfloat16(configuration),
        )?,
        loss_record(loss)?,
    ])?;
    let gradient_snapshot = pack(gradients)?;
    let snapshot_artifact =
        verb_publication::declared_output(request, "gradient_snapshot", &gradient_snapshot)?;
    Ok(ReverseOutputs {
        backward_output,
        gradient_snapshot,
        snapshot_artifact,
    })
}

/// Converts every gradient entry into canonical binary32 TensorPack records.
pub(super) fn gradient_records(
    registry: &crate::CubeClGradientRegistry,
) -> Result<Vec<TensorRecord>, OperationFailure> {
    registry
        .entries()
        .iter()
        .map(|entry| binary32_record(entry.canonical_name(), entry.shape(), entry.values()))
        .collect()
}

/// The loss, input gradient, parameter gradients and bound source identities of one reverse pass.
pub(super) struct BackwardProduct {
    pub(super) loss: f32,
    pub(super) input_gradient: HostTensor<f32>,
    pub(super) gradients: Vec<TensorRecord>,
    pub(super) generation: String,
    pub(super) fingerprint: String,
}

impl BackwardProduct {
    /// Projects one completed backward result and its authenticated parameter engine into
    /// publication-ready tensors and lineage identities.
    pub(super) fn from_result(
        engine: &crate::InitializedCubeClEngine,
        result: &crate::CubeClGraphBackwardResult,
    ) -> Result<Self, OperationFailure> {
        let registry = result.gradient_registry();
        let gradients = gradient_records(registry)?;
        Ok(Self {
            loss: result.loss(),
            input_gradient: HostTensor {
                shape: result.input_gradient_shape().clone(),
                values: result.input_gradient_values().to_vec(),
            },
            gradients,
            generation: registry.source_parameter_generation_id().to_owned(),
            fingerprint: super::optimizer_transaction::source_fingerprint(engine)?
                .as_str()
                .to_owned(),
        })
    }
}

/// The members of one reverse and the provenance naming its gradient snapshot record.
pub(super) fn reverse_outcome(
    outputs: ReverseOutputs,
    snapshot: ProtocolJsonValue,
) -> PreparedOutcome {
    let provenance = object(vec![
        ("snapshots", array([snapshot])),
        ("train_steps", array([])),
        ("selftest", ProtocolJsonValue::Null),
        ("update_evidence", ProtocolJsonValue::Null),
        ("source_state_configuration_sha256", ProtocolJsonValue::Null),
    ]);
    Ok((
        vec![
            kamerton_runner_support::PublishedMember::new(
                "backward_output",
                outputs.backward_output,
            ),
            kamerton_runner_support::PublishedMember::new(
                "gradient_snapshot",
                outputs.gradient_snapshot,
            ),
        ],
        provenance,
    ))
}
