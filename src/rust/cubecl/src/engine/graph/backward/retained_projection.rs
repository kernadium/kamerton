//! Storage-aware reverse of one retained bias-free projection boundary.
//!
//! Stored operands are widened exactly to binary32; the input gradient is an activation gradient
//! with one store in the graph storage, and the weight gradient has its one binary32 store.

use cubecl::prelude::Client;
use cubecl::std::tensor::TensorHandle;
use kamerton_contracts::v1::DenseProjectionShape;

use crate::dense_backward::DenseBackwardHostDimensions;
use crate::graph_support::{PassStatus, empty_tensor};
use crate::host_boundary::HostTensorShape;
use crate::library_matmul::{self, MatrixOperand};
use crate::{CubeClGraphStage, CubeClGraphTensorRole};

use super::super::CubeClGraphBackwardError;
use super::super::forward_state::ResidentTensor;
use super::super::graph_storage::GraphStorageDataType;
use super::operations::{ProjectionGradients, checked_resident};

pub(super) fn execute(
    client: &Client,
    status: &PassStatus,
    input: &ResidentTensor,
    compute_weight: &ResidentTensor,
    result_gradient: &ResidentTensor,
    shape: &DenseProjectionShape,
    storage_data_type: GraphStorageDataType,
) -> Result<ProjectionGradients, CubeClGraphBackwardError> {
    validate_retained(
        input,
        compute_weight,
        result_gradient,
        shape,
        storage_data_type,
    )?;
    // Validates every host extent before any device work.
    DenseBackwardHostDimensions::new(shape)?;
    let stage = CubeClGraphStage::DenseInputGradient;
    let input_host = HostTensorShape::new(shape.input(), CubeClGraphTensorRole::DenseInput)?;
    let weight_host = HostTensorShape::new(shape.weight(), CubeClGraphTensorRole::DenseWeight)?;
    let result_host = HostTensorShape::new(shape.result(), CubeClGraphTensorRole::ResultGradient)?;
    // The library reads the operands as stored (BF16 or FP32), except on the CPU test runtime,
    // which multiplies FP32 copies of BF16 operands.
    let as_stored = library_matmul::reads_stored(client, input.tensor().dtype)?;
    let operand = |tensor: &ResidentTensor, dimensions: &[usize]| {
        if as_stored {
            Ok(tensor.tensor().clone())
        } else {
            storage_data_type.widen_to_binary32(client, tensor.tensor(), dimensions, stage)
        }
    };
    let launch_tensors = InputProjectionLaunchTensors {
        compute_weight: operand(compute_weight, weight_host.dimensions())?,
        result_gradient: operand(result_gradient, result_host.dimensions())?,
        input_gradient: empty_tensor(client, stage, input_host.dimensions())?,
        input: operand(input, input_host.dimensions())?,
        weight_gradient: empty_tensor(
            client,
            CubeClGraphStage::DenseWeightGradient,
            weight_host.dimensions(),
        )?,
    };
    launch(client, &launch_tensors)?;
    status.check_finite(client, &launch_tensors.input_gradient, stage)?;
    let input_gradient = storage_data_type.round_binary32_in_pass(
        client,
        status,
        &launch_tensors.input_gradient,
        input_host.dimensions(),
        stage,
    )?;
    Ok(ProjectionGradients {
        input: ResidentTensor::new(shape.input().clone(), input_gradient, storage_data_type),
        weight: checked_resident(
            client,
            status,
            shape.weight(),
            launch_tensors.weight_gradient,
            CubeClGraphStage::DenseWeightGradient,
        )?,
        bias: None,
    })
}

/// Requires the retained operands and the incoming gradient in the graph storage.
fn validate_retained(
    input: &ResidentTensor,
    compute_weight: &ResidentTensor,
    result_gradient: &ResidentTensor,
    shape: &DenseProjectionShape,
    storage_data_type: GraphStorageDataType,
) -> Result<(), CubeClGraphBackwardError> {
    if input.shape() != shape.input()
        || compute_weight.shape() != shape.weight()
        || result_gradient.shape() != shape.result()
        || input.storage_data_type() != storage_data_type
        || compute_weight.storage_data_type() != storage_data_type
        || result_gradient.storage_data_type() != storage_data_type
    {
        Err(CubeClGraphBackwardError::RetainedStateMismatch)
    } else {
        Ok(())
    }
}

struct InputProjectionLaunchTensors {
    compute_weight: TensorHandle,
    result_gradient: TensorHandle,
    input_gradient: TensorHandle,
    input: TensorHandle,
    weight_gradient: TensorHandle,
}

fn launch(
    client: &Client,
    tensors: &InputProjectionLaunchTensors,
) -> Result<(), CubeClGraphBackwardError> {
    // input_gradient[batch, input] = sum over output of dY[batch, output] * W[output, input].
    library_matmul::multiply(
        client,
        MatrixOperand::Stored(&tensors.result_gradient),
        MatrixOperand::Stored(&tensors.compute_weight),
        &tensors.input_gradient,
    )?;
    // weight_gradient[output, input] = sum over batch of dY[batch, output] * x[batch, input],
    // kept in FP32 as the master gradient (never rounded).
    library_matmul::multiply(
        client,
        MatrixOperand::Transposed(&tensors.result_gradient),
        MatrixOperand::Stored(&tensors.input),
        &tensors.weight_gradient,
    )?;
    Ok(())
}
