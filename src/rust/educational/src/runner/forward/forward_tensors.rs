//! Exact ordinary-forward TensorPack inventories over the existing shared codec.

use super::super::artifact_authentication::AuthenticatedInputs;
use super::super::operation_error::OperationFailure;
use crate::configuration::{AdmittedConfiguration, LossIdentity};
use crate::data_type::{Tensor, TensorElement, TensorView};
use crate::engine::{GraphOutputView, GraphTarget};
use kamerton_contracts::v1::{ElementDataType, EngineRequest};
use kamerton_tensorpack::{
    TensorName, TensorPackResourceBudget, TensorRecord, decode_tensorpack, encode_tensorpack,
};

pub(in crate::runner) enum ForwardTarget {
    MeanSquaredError(Tensor<f32>),
    SoftmaxCrossEntropy(Tensor<u32>),
}

impl ForwardTarget {
    pub(in crate::runner) fn view(&self) -> Result<GraphTarget<'_>, OperationFailure> {
        match self {
            Self::MeanSquaredError(tensor) => Ok(GraphTarget::MeanSquaredError(
                tensor.view().map_err(OperationFailure::usage)?,
            )),
            Self::SoftmaxCrossEntropy(tensor) => Ok(GraphTarget::SoftmaxCrossEntropy(
                tensor.view().map_err(OperationFailure::usage)?,
            )),
        }
    }
}

pub(in crate::runner) fn input(
    request: &EngineRequest,
    authenticated: &AuthenticatedInputs,
    configuration: &AdmittedConfiguration,
) -> Result<Tensor<f32>, OperationFailure> {
    input_role(request, authenticated, configuration, "input")
}

pub(in crate::runner) fn input_role(
    request: &EngineRequest,
    authenticated: &AuthenticatedInputs,
    configuration: &AdmittedConfiguration,
    role: &str,
) -> Result<Tensor<f32>, OperationFailure> {
    let batch = configuration
        .workload_configuration()
        .ok_or_else(|| OperationFailure::usage("workload absent"))?
        .batch_size() as u64;
    let shape = [
        batch,
        configuration.model_configuration().input_width() as u64,
    ];
    binary32(record(
        request,
        authenticated,
        role,
        "input",
        &shape,
        ElementDataType::Binary32,
    )?)
}

pub(in crate::runner) fn target(
    request: &EngineRequest,
    authenticated: &AuthenticatedInputs,
    configuration: &AdmittedConfiguration,
) -> Result<ForwardTarget, OperationFailure> {
    target_role(request, authenticated, configuration, "target")
}

pub(in crate::runner) fn target_role(
    request: &EngineRequest,
    authenticated: &AuthenticatedInputs,
    configuration: &AdmittedConfiguration,
    role: &str,
) -> Result<ForwardTarget, OperationFailure> {
    let workload = configuration
        .workload_configuration()
        .ok_or_else(|| OperationFailure::usage("workload absent"))?;
    let batch = workload.batch_size() as u64;
    match workload.loss_identity() {
        Some(LossIdentity::MeanSquaredError) => {
            Ok(ForwardTarget::MeanSquaredError(binary32(record(
                request,
                authenticated,
                role,
                "target",
                &[
                    batch,
                    configuration.model_configuration().output_width() as u64,
                ],
                ElementDataType::Binary32,
            )?)?))
        }
        Some(LossIdentity::SoftmaxCrossEntropy) => {
            let record = record(
                request,
                authenticated,
                role,
                "target",
                &[batch],
                ElementDataType::Unsigned32,
            )?;
            let values = words(&record)?
                .into_iter()
                .map(u32::from_le_bytes)
                .collect();
            Ok(ForwardTarget::SoftmaxCrossEntropy(
                Tensor::new(values, record.shape().clone()).map_err(OperationFailure::usage)?,
            ))
        }
        None => Err(OperationFailure::usage("target has no configured loss")),
    }
}

fn record(
    request: &EngineRequest,
    authenticated: &AuthenticatedInputs,
    role: &str,
    tensor_name: &str,
    shape: &[u64],
    dtype: ElementDataType,
) -> Result<TensorRecord, OperationFailure> {
    let bytes = authenticated
        .bytes(role)
        .ok_or_else(|| OperationFailure::io("authenticated tensor is absent"))?;
    let artifact = request
        .inputs()
        .iter()
        .find(|artifact| artifact.name() == role)
        .ok_or_else(|| OperationFailure::usage("tensor role absent"))?;
    let budget = TensorPackResourceBudget::new(
        bytes.len() as u64,
        u32::try_from(bytes.len()).map_err(OperationFailure::io)?,
        bytes.len() as u64,
    );
    let mut records =
        decode_tensorpack(bytes, artifact.sha256(), budget).map_err(OperationFailure::io)?;
    if records.len() != 1 {
        return Err(OperationFailure::usage(
            "forward source must contain exactly one tensor",
        ));
    }
    let record = records
        .pop()
        .ok_or_else(|| OperationFailure::usage("source tensor absent"))?;
    if record.name().as_str() != tensor_name
        || record.dimensions() != shape
        || record.data_type() != dtype
    {
        return Err(OperationFailure::usage(
            "forward source tensor name, dtype or shape differs",
        ));
    }
    Ok(record)
}

fn words(record: &TensorRecord) -> Result<Vec<[u8; 4]>, OperationFailure> {
    let mut words = Vec::new();
    words
        .try_reserve_exact(record.payload().len() / 4)
        .map_err(OperationFailure::io)?;
    for word in record.payload().as_chunks::<4>().0 {
        words.push(*word);
    }
    Ok(words)
}

fn binary32(record: TensorRecord) -> Result<Tensor<f32>, OperationFailure> {
    let values = words(&record)?
        .into_iter()
        .map(f32::from_le_bytes)
        .collect();
    Tensor::new(values, record.shape().clone()).map_err(OperationFailure::usage)
}

pub(in crate::runner) fn output(view: GraphOutputView<'_>) -> Result<Vec<u8>, OperationFailure> {
    encode_tensorpack(vec![output_record("output", view)?]).map_err(OperationFailure::io)
}

pub(in crate::runner) fn output_record(
    name: &str,
    view: GraphOutputView<'_>,
) -> Result<TensorRecord, OperationFailure> {
    match view {
        GraphOutputView::Binary32(view) => encode_output(name, &view, f32::to_le_bytes),
        GraphOutputView::BFloat16(view) => {
            encode_output(name, &view, |value| value.to_bits().to_le_bytes())
        }
    }
}

fn encode_output<Element: TensorElement + Copy, const WIDTH: usize>(
    name: &str,
    view: &TensorView<'_, Element>,
    bytes: fn(Element) -> [u8; WIDTH],
) -> Result<TensorRecord, OperationFailure> {
    let mut payload = Vec::new();
    let extent = view
        .shape()
        .element_count()
        .checked_mul(view.element_data_type().byte_count())
        .and_then(|value| usize::try_from(value).ok())
        .ok_or_else(|| OperationFailure::io("output extent overflow"))?;
    payload
        .try_reserve_exact(extent)
        .map_err(OperationFailure::io)?;
    let [rows, columns] = view.shape().dimensions() else {
        return Err(OperationFailure::usage("output rank differs"));
    };
    for row in 0..*rows {
        for column in 0..*columns {
            payload.extend_from_slice(&bytes(
                *view
                    .value_at(&[row, column])
                    .map_err(OperationFailure::usage)?,
            ));
        }
    }
    tensor_record(
        name,
        view.element_data_type(),
        view.shape().dimensions().to_vec(),
        payload,
    )
}

pub(in crate::runner) fn loss(tensor: &Tensor<f32>) -> Result<Vec<u8>, OperationFailure> {
    let value = tensor
        .values()
        .first()
        .ok_or_else(|| OperationFailure::usage("loss scalar absent"))?;
    pack(
        "loss",
        ElementDataType::Binary32,
        Vec::new(),
        value.to_le_bytes().to_vec(),
    )
}

fn pack(
    name: &str,
    dtype: ElementDataType,
    shape: Vec<u64>,
    payload: Vec<u8>,
) -> Result<Vec<u8>, OperationFailure> {
    encode_tensorpack(vec![tensor_record(name, dtype, shape, payload)?])
        .map_err(OperationFailure::io)
}

pub(in crate::runner) fn tensor_record(
    name: &str,
    dtype: ElementDataType,
    shape: Vec<u64>,
    payload: Vec<u8>,
) -> Result<TensorRecord, OperationFailure> {
    let record = TensorRecord::new(
        TensorName::parse(name).map_err(OperationFailure::io)?,
        dtype,
        shape,
        payload,
    )
    .map_err(OperationFailure::io)?;
    Ok(record)
}
