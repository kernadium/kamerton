//! Actual resident Burn graph forward and same-pass scalar loss over authenticated sources.

use super::parameter_authority::Failure;
use crate::engine::{
    BurnEngineStateError, BurnGraphTarget, BurnParameterGenerationId, capture_parameters, forward,
    forward_without_retention,
};
use kamerton_configuration::{AdmittedConfiguration, LossIdentity};
use kamerton_contracts::v1::{ElementDataType, EngineRequest, TensorShape};
use kamerton_runner_support::{AuthenticatedInputs, PublishedMember};
use kamerton_tensorpack::{
    TensorName, TensorPackResourceBudget, TensorRecord, decode_tensorpack, encode_tensorpack,
};

pub(super) struct CapturedGraph {
    pub(super) engine: crate::engine::InitializedBurnEngine,
    pub(super) prediction: crate::engine::BurnGraphForwardResult,
    pub(super) target: Option<Target>,
    pub(super) batch_identity: String,
    pub(super) fingerprint: BurnParameterGenerationId,
    forward_loss: Option<f32>,
}

pub(super) fn forward_products(
    invocation: &kamerton_runner_support::RunnerInvocation,
    request: &EngineRequest,
    authenticated: &AuthenticatedInputs,
    configuration: &AdmittedConfiguration,
    generation: Option<BurnParameterGenerationId>,
) -> Result<super::PublishedPhase, Failure> {
    let graph = capture_mode(request, authenticated, configuration, generation, false)?;
    let result = &graph.prediction;
    let output = stored_payload(result.output_values(), result.activation_data_type());
    let mut products = vec![PublishedMember::new(
        "output",
        encode(
            "output",
            result.activation_data_type(),
            result.output_shape().dimensions(),
            output,
        )?,
    )];
    if let Some(loss) = graph.forward_loss {
        products.push(PublishedMember::new(
            "loss",
            encode(
                "loss",
                ElementDataType::Binary32,
                &[],
                loss.to_le_bytes().to_vec(),
            )?,
        ));
    }
    let mut provenance = super::outcome::provenance(None);
    if request
        .expected_outputs()
        .iter()
        .any(|output| output.name() == "activation_cache")
    {
        let records = crate::engine::export_activation_cache(&graph.engine, &graph.prediction)
            .map_err(super::outcome::execution_failure)?;
        let payload = encode_tensorpack(records).map_err(|reason| (1, reason.to_string()))?;
        let producer = super::snapshot::producer(
            invocation.source_context(),
            request.requested_execution().backend_id(),
        )?;
        let cache = super::snapshot::cache(
            request,
            configuration,
            (
                graph.engine.parameter_generation_id().as_str(),
                graph.fingerprint.as_str(),
            ),
            &payload,
            producer,
        )?;
        provenance = super::snapshot::provenance([cache]);
        products.push(PublishedMember::new("activation_cache", payload));
    }
    Ok((products, provenance))
}

pub(super) fn capture(
    request: &EngineRequest,
    authenticated: &AuthenticatedInputs,
    configuration: &AdmittedConfiguration,
    generation: Option<BurnParameterGenerationId>,
) -> Result<CapturedGraph, Failure> {
    capture_mode(request, authenticated, configuration, generation, true)
}

fn capture_mode(
    request: &EngineRequest,
    authenticated: &AuthenticatedInputs,
    configuration: &AdmittedConfiguration,
    generation: Option<BurnParameterGenerationId>,
    retain_autodiff: bool,
) -> Result<CapturedGraph, Failure> {
    let mut sources = sources(request, authenticated, configuration)?;
    let retain_cache = !retain_autodiff
        && request
            .expected_outputs()
            .iter()
            .any(|output| output.name() == "activation_cache");
    if retain_cache {
        sources.batch_identity = super::batch_identity::contents(
            super::batch_identity::logical_content(declared(request, "input")?, "input"),
            kamerton_contracts::v1::ProtocolJsonValue::Null,
        )?;
    }
    let parameters = declared(request, "parameters")?;
    let parameter_bytes = authenticated
        .bytes("parameters")
        .ok_or_else(|| malformed("parameter bytes absent"))?;
    let (mut engine, fingerprint) = capture_parameters(
        configuration,
        parameter_bytes,
        parameters.sha256(),
        generation,
    )
    .map_err(state_failure)?;
    super::ordinary_capability::require(configuration.execution_configuration())?;
    let (result, forward_loss) = if retain_autodiff {
        (
            forward(
                &mut engine,
                &sources.shape,
                &sources.values,
                &sources.batch_identity,
            )
            .map_err(super::outcome::execution_failure)?,
            None,
        )
    } else if retain_cache {
        let forward = crate::engine::forward_with_cache_retention(
            &mut engine,
            &sources.shape,
            &sources.values,
            &sources.batch_identity,
        )
        .map_err(super::outcome::execution_failure)?;
        let loss = sources
            .target
            .as_ref()
            .map(|target| crate::engine::evaluate_retained_loss(&engine, &forward, &target.view()))
            .transpose()
            .map_err(super::outcome::execution_failure)?;
        (forward, loss)
    } else {
        forward_without_retention(
            &mut engine,
            &sources.shape,
            &sources.values,
            &sources.batch_identity,
            sources.target.as_ref().map(Target::view).as_ref(),
        )
        .map_err(super::outcome::execution_failure)?
    };
    Ok(CapturedGraph {
        engine,
        prediction: result,
        target: sources.target,
        batch_identity: sources.batch_identity,
        fingerprint,
        forward_loss,
    })
}

pub(super) struct GraphSources {
    pub(super) shape: TensorShape,
    pub(super) values: Vec<f32>,
    pub(super) target: Option<Target>,
    pub(super) batch_identity: String,
}

pub(super) struct RequiredGraphSources {
    pub(super) shape: TensorShape,
    pub(super) values: Vec<f32>,
    pub(super) target: Target,
    pub(super) batch_identity: String,
}

pub(super) fn required_sources_named(
    request: &EngineRequest,
    authenticated: &AuthenticatedInputs,
    configuration: &AdmittedConfiguration,
    roles: (&str, &str),
) -> Result<RequiredGraphSources, Failure> {
    let sources = sources_named(request, authenticated, configuration, roles)?;
    let target = sources.target.ok_or_else(|| usage("train target absent"))?;
    Ok(RequiredGraphSources {
        shape: sources.shape,
        values: sources.values,
        target,
        batch_identity: sources.batch_identity,
    })
}

pub(super) fn sources(
    request: &EngineRequest,
    authenticated: &AuthenticatedInputs,
    configuration: &AdmittedConfiguration,
) -> Result<GraphSources, Failure> {
    sources_named(request, authenticated, configuration, ("input", "target"))
}

pub(super) fn sources_named(
    request: &EngineRequest,
    authenticated: &AuthenticatedInputs,
    configuration: &AdmittedConfiguration,
    roles: (&str, &str),
) -> Result<GraphSources, Failure> {
    let workload = configuration
        .workload_configuration()
        .ok_or_else(|| usage("workload absent"))?;
    let model = configuration.model_configuration();
    let batch = extent(workload.batch_size())?;
    let input = record(
        request,
        authenticated,
        (roles.0, "input"),
        &[batch, extent(model.input_width())?],
        ElementDataType::Binary32,
    )?;
    let input_values = binary32(&input)?;
    let target = target(
        request,
        authenticated,
        workload.loss_identity(),
        roles.1,
        batch,
        extent(model.output_width())?,
    )?;
    let batch_identity = super::batch_identity::of(request, roles)?;
    Ok(GraphSources {
        shape: input.shape().clone(),
        values: input_values,
        target,
        batch_identity,
    })
}

pub(super) enum Target {
    MeanSquaredError(TensorShape, Vec<f32>),
    SoftmaxCrossEntropy(TensorShape, Vec<u32>),
}

impl Target {
    pub(super) fn view(&self) -> BurnGraphTarget<'_> {
        match self {
            Self::MeanSquaredError(shape, values) => {
                BurnGraphTarget::MeanSquaredError { shape, values }
            }
            Self::SoftmaxCrossEntropy(shape, class_index) => {
                BurnGraphTarget::SoftmaxCrossEntropy { shape, class_index }
            }
        }
    }

    pub(super) fn from_record(
        loss: LossIdentity,
        record: &TensorRecord,
        batch: u64,
        output_width: u64,
    ) -> Result<Self, Failure> {
        match loss {
            LossIdentity::MeanSquaredError => {
                if record.data_type() != ElementDataType::Binary32
                    || record.dimensions() != [batch, output_width]
                {
                    return Err(usage("target dtype or shape differs"));
                }
                Ok(Self::MeanSquaredError(
                    record.shape().clone(),
                    binary32(record)?,
                ))
            }
            LossIdentity::SoftmaxCrossEntropy => {
                if record.data_type() != ElementDataType::Unsigned32
                    || record.dimensions() != [batch]
                {
                    return Err(usage("target dtype or shape differs"));
                }
                let values: Vec<_> = record
                    .payload()
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .copied()
                    .map(u32::from_le_bytes)
                    .collect();
                if values.iter().any(|&value| u64::from(value) >= output_width) {
                    return Err(usage("class target is outside output width"));
                }
                Ok(Self::SoftmaxCrossEntropy(record.shape().clone(), values))
            }
        }
    }
}

pub(super) fn target(
    request: &EngineRequest,
    authenticated: &AuthenticatedInputs,
    loss: Option<LossIdentity>,
    role: &str,
    batch: u64,
    output_width: u64,
) -> Result<Option<Target>, Failure> {
    match loss {
        None => Ok(None),
        Some(LossIdentity::MeanSquaredError) => {
            let record = record(
                request,
                authenticated,
                (role, "target"),
                &[batch, output_width],
                ElementDataType::Binary32,
            )?;
            Target::from_record(LossIdentity::MeanSquaredError, &record, batch, output_width)
                .map(Some)
        }
        Some(LossIdentity::SoftmaxCrossEntropy) => {
            let record = record(
                request,
                authenticated,
                (role, "target"),
                &[batch],
                ElementDataType::Unsigned32,
            )?;
            Target::from_record(
                LossIdentity::SoftmaxCrossEntropy,
                &record,
                batch,
                output_width,
            )
            .map(Some)
        }
    }
}

fn record(
    request: &EngineRequest,
    authenticated: &AuthenticatedInputs,
    (role, tensor_name): (&str, &str),
    dimensions: &[u64],
    dtype: ElementDataType,
) -> Result<TensorRecord, Failure> {
    let bytes = authenticated
        .bytes(role)
        .ok_or_else(|| malformed("authenticated tensor bytes absent"))?;
    let budget = TensorPackResourceBudget::new(
        bytes.len() as u64,
        u32::try_from(bytes.len()).unwrap_or(u32::MAX),
        bytes.len() as u64,
    );
    let mut records = decode_tensorpack(bytes, declared(request, role)?.sha256(), budget)
        .map_err(|error| (4, error.to_string()))?;
    let record = records
        .pop()
        .filter(|_| records.is_empty())
        .ok_or_else(|| usage("graph source requires exactly one tensor"))?;
    if record.name().as_str() != tensor_name
        || record.dimensions() != dimensions
        || record.data_type() != dtype
    {
        return Err(usage("graph tensor name, dtype or dimensions differ"));
    }
    Ok(record)
}

fn binary32(record: &TensorRecord) -> Result<Vec<f32>, Failure> {
    let values: Vec<_> = record
        .payload()
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect();
    if values.iter().any(|value| !value.is_finite()) {
        return Err((3, "graph input contains a nonfinite value".into()));
    }
    Ok(values)
}

pub(super) fn encode(
    name: &str,
    dtype: ElementDataType,
    dimensions: &[u64],
    payload: Vec<u8>,
) -> Result<Vec<u8>, Failure> {
    let name = TensorName::parse(name).map_err(|error| (1, error.to_string()))?;
    let record = TensorRecord::new(name, dtype, dimensions.to_vec(), payload)
        .map_err(|error| (1, error.to_string()))?;
    encode_tensorpack(vec![record]).map_err(|error| (1, error.to_string()))
}

pub(super) fn declared<'a>(
    request: &'a EngineRequest,
    role: &str,
) -> Result<&'a kamerton_contracts::v1::ArtifactReference, Failure> {
    request
        .inputs()
        .iter()
        .find(|value| value.name() == role)
        .ok_or_else(|| usage("required input role absent"))
}
fn extent(value: i32) -> Result<u64, Failure> {
    u64::try_from(value).map_err(|_| usage("negative extent"))
}
fn usage(reason: &str) -> Failure {
    (2, reason.into())
}
fn malformed(reason: &str) -> Failure {
    (4, reason.into())
}

pub(super) fn state_failure(error: BurnEngineStateError) -> Failure {
    let code = match &error {
        BurnEngineStateError::NonFiniteMaterialized { .. } => 3,
        BurnEngineStateError::TensorPack(_)
        | BurnEngineStateError::ArtifactByteCountMismatch { .. } => 4,
        BurnEngineStateError::Configuration(_)
        | BurnEngineStateError::ResourceBudgetOverflow
        | BurnEngineStateError::ParameterInventoryMismatch
        | BurnEngineStateError::ParameterGenerationMismatch => 2,
        _ => return super::outcome::execution_failure(error),
    };
    (code, error.to_string())
}

/// Encodes values already rounded by the actual producer's declared store.
pub(in crate::process) fn stored_payload(values: &[f32], dtype: ElementDataType) -> Vec<u8> {
    match dtype {
        ElementDataType::BFloat16 => values
            .iter()
            .flat_map(|value| burn::tensor::bf16::from_f32(*value).to_bits().to_le_bytes())
            .collect(),
        _ => values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect(),
    }
}

#[cfg(test)]
mod when_graph_targets_are_admitted_tests;
