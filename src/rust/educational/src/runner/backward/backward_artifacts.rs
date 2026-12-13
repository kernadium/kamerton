//! Exact backward TensorPacks shared by standalone backward and composed training.

use super::super::operation_error::OperationFailure;
use crate::engine::{GraphBackwardResult, GraphInputGradient, GraphOutputView};
use kamerton_contracts::v1::ElementDataType;
use kamerton_tensorpack::encode_tensorpack;

pub(in crate::runner) fn backward_output(
    backward: &GraphBackwardResult,
) -> Result<Vec<u8>, OperationFailure> {
    let input = match backward.input_gradient() {
        GraphInputGradient::Binary32(tensor) => {
            GraphOutputView::Binary32(tensor.view().map_err(OperationFailure::failed)?)
        }
        GraphInputGradient::BFloat16(tensor) => {
            GraphOutputView::BFloat16(tensor.view().map_err(OperationFailure::failed)?)
        }
    };
    let loss = backward.loss().values()[0];
    let records = vec![
        super::super::forward::forward_tensors::output_record("input_gradient", input)?,
        super::super::forward::forward_tensors::tensor_record(
            "loss",
            ElementDataType::Binary32,
            Vec::new(),
            loss.to_le_bytes().to_vec(),
        )?,
    ];
    encode_tensorpack(records).map_err(OperationFailure::failed)
}

pub(in crate::runner) fn gradient_snapshot(
    backward: &GraphBackwardResult,
) -> Result<Vec<u8>, OperationFailure> {
    let records = backward
        .gradient_registry()
        .entries()
        .iter()
        .map(|entry| {
            super::super::forward::forward_tensors::tensor_record(
                entry.canonical_name(),
                ElementDataType::Binary32,
                entry.tensor().shape().dimensions().to_vec(),
                entry
                    .tensor()
                    .values()
                    .iter()
                    .flat_map(|value| value.to_le_bytes())
                    .collect(),
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    encode_tensorpack(records).map_err(OperationFailure::failed)
}
