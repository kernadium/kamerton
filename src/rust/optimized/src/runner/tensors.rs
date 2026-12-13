//! Exact engine-side raw input/target inventories and native output transport.

use crate::engine::{BackwardResult, Target};
use kamerton_configuration::{AdmittedConfiguration, LossIdentity};
use kamerton_contracts::v1::{ElementDataType, EngineRequest};
use kamerton_host_runner::{
    operation_error::OperationFailure,
    training_state::{bytes, reference},
};
use kamerton_runner_support::AuthenticatedInputs;
use kamerton_tensorpack::{
    TensorName, TensorPackResourceBudget, TensorRecord, decode_tensorpack, encode_tensorpack,
};

pub(super) enum TargetValues {
    Mse(Vec<f32>),
    Classes(Vec<u32>),
}

impl TargetValues {
    pub(super) fn target(&self) -> Target<'_> {
        match self {
            Self::Mse(values) => Target::MeanSquaredError(values),
            Self::Classes(values) => Target::SoftmaxCrossEntropy(values),
        }
    }
}

pub(super) fn input(
    request: &EngineRequest,
    inputs: &AuthenticatedInputs,
    configuration: &AdmittedConfiguration,
    role: &str,
) -> Result<Vec<f32>, OperationFailure> {
    let batch = workload_batch(configuration)?;
    let record = source(
        request,
        inputs,
        role,
        "input",
        &[
            batch as u64,
            configuration.model_configuration().input_width() as u64,
        ],
        ElementDataType::Binary32,
    )?;
    binary32(&record)
}

pub(super) fn target(
    request: &EngineRequest,
    inputs: &AuthenticatedInputs,
    configuration: &AdmittedConfiguration,
    role: &str,
) -> Result<TargetValues, OperationFailure> {
    let workload = configuration
        .workload_configuration()
        .ok_or_else(|| OperationFailure::usage("workload absent"))?;
    let batch = workload.batch_size() as u64;
    match workload.loss_identity() {
        Some(LossIdentity::MeanSquaredError) => Ok(TargetValues::Mse(binary32(&source(
            request,
            inputs,
            role,
            "target",
            &[
                batch,
                configuration.model_configuration().output_width() as u64,
            ],
            ElementDataType::Binary32,
        )?)?)),
        Some(LossIdentity::SoftmaxCrossEntropy) => {
            let record = source(
                request,
                inputs,
                role,
                "target",
                &[batch],
                ElementDataType::Unsigned32,
            )?;
            Ok(TargetValues::Classes(
                record
                    .payload()
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|word| u32::from_le_bytes(*word))
                    .collect(),
            ))
        }
        None => Err(OperationFailure::usage("target requires configured loss")),
    }
}

pub(super) fn workload_batch(
    configuration: &AdmittedConfiguration,
) -> Result<usize, OperationFailure> {
    configuration
        .workload_configuration()
        .map(|workload| workload.batch_size() as usize)
        .ok_or_else(|| OperationFailure::usage("workload absent"))
}

fn source(
    request: &EngineRequest,
    inputs: &AuthenticatedInputs,
    role: &str,
    name: &str,
    shape: &[u64],
    dtype: ElementDataType,
) -> Result<TensorRecord, OperationFailure> {
    let payload = bytes(inputs, role)?;
    let artifact = reference(request, role)?;
    let mut records = decode_tensorpack(
        payload,
        artifact.sha256(),
        TensorPackResourceBudget::new(payload.len() as u64, 1, payload.len() as u64),
    )
    .map_err(OperationFailure::io)?;
    if records.len() != 1 {
        return Err(OperationFailure::usage("one raw source tensor required"));
    }
    let record = records
        .pop()
        .ok_or_else(|| OperationFailure::usage("raw tensor absent"))?;
    if record.name().as_str() != name || record.dimensions() != shape || record.data_type() != dtype
    {
        return Err(OperationFailure::usage(
            "raw tensor name/dtype/shape differs",
        ));
    }
    Ok(record)
}

fn binary32(record: &TensorRecord) -> Result<Vec<f32>, OperationFailure> {
    let values: Vec<_> = record
        .payload()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| f32::from_le_bytes(*word))
        .collect();
    if values.iter().any(|value| !value.is_finite()) {
        return Err(OperationFailure {
            class: kamerton_host_runner::operation_error::OperationFailureClass::NonFinite,
            message: "raw tensor contains nonfinite values".into(),
        });
    }
    Ok(values)
}

pub(super) fn loss_record(loss: f32) -> Result<TensorRecord, OperationFailure> {
    if !loss.is_finite() {
        return Err(OperationFailure::failed("native loss is not finite"));
    }
    TensorRecord::new(
        TensorName::parse("loss").map_err(OperationFailure::failed)?,
        ElementDataType::Binary32,
        Vec::new(),
        loss.to_le_bytes().to_vec(),
    )
    .map_err(OperationFailure::failed)
}

pub(super) fn backward(result: &BackwardResult) -> Result<Vec<u8>, OperationFailure> {
    encode_tensorpack(vec![
        result.input_gradient().record("input_gradient")?,
        loss_record(result.loss())?,
    ])
    .map_err(OperationFailure::failed)
}
