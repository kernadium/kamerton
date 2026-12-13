//! Device-tensor forward operations composed from the existing rust_cubecl kernel launch adapters.

use cubecl::prelude::Client;
use cubecl::std::tensor::TensorHandle;
use kamerton_contracts::v1::{DenseProjectionShape, TensorShape};

use crate::dense_forward::{DenseDispatchGeometry, kernel as dense_kernel};
use crate::graph_support::{PassStatus, empty_tensor};
use crate::host_boundary::HostTensorShape;
use crate::library_matmul::{self, MatrixOperand};
use crate::residual::kernel as residual_kernel;
use crate::silu_swiglu::kernel as gated_kernel;
use crate::{CubeClGraphStage, CubeClGraphTensorRole};

use super::super::forward_state::ResidentTensor;
use super::super::graph_storage::GraphStorageDataType;
use super::super::{
    CubeClGraphForwardError, CubeClParameterRegistry, CubeClParameterRegistryEntry,
};
use super::parameters::Parameters;

pub(super) struct ProjectionForwardState {
    pub(super) compute_weight: ResidentTensor,
    pub(super) projection: ResidentTensor,
}

/// One projection evaluated before its declared store: the binary32 dot products are still wide.
pub(super) struct WideProjection {
    pub(super) compute_weight: ResidentTensor,
    pub(super) result: TensorHandle,
}

/// Evaluates one bias-free projection and performs its single declared store.
pub(super) fn project(
    client: &Client,
    status: &PassStatus,
    parameters: &Parameters<'_>,
    input: &ResidentTensor,
    weight_name: &str,
    shape: &DenseProjectionShape,
    stage: CubeClGraphStage,
) -> Result<ProjectionForwardState, CubeClGraphForwardError> {
    let wide = project_wide(client, status, parameters, input, weight_name, shape, stage)?;
    let storage_data_type = input.storage_data_type();
    let result_host = HostTensorShape::new(shape.result(), CubeClGraphTensorRole::MatrixResult)?;
    let projection = storage_data_type.round_binary32_in_pass(
        client,
        status,
        &wide.result,
        result_host.dimensions(),
        stage,
    )?;
    Ok(ProjectionForwardState {
        compute_weight: wide.compute_weight,
        projection: ResidentTensor::new(shape.result().clone(), projection, storage_data_type),
    })
}

/// Evaluates one projection over rounded-in compute operands with binary32 accumulation.
///
/// The weight is rounded once to the compute storage and retained for the reverse pass; the
/// binary32 result is not stored, so a biased output head can add its bias before its one store.
pub(super) fn project_wide(
    client: &Client,
    status: &PassStatus,
    parameters: &Parameters<'_>,
    input: &ResidentTensor,
    weight_name: &str,
    shape: &DenseProjectionShape,
    stage: CubeClGraphStage,
) -> Result<WideProjection, CubeClGraphForwardError> {
    if input.shape() != shape.input() {
        return Err(CubeClGraphForwardError::RetainedStateMismatch);
    }
    let storage_data_type = input.storage_data_type();
    let operand = parameters.operand(
        client,
        status,
        weight_name,
        shape.weight(),
        storage_data_type,
        stage,
    )?;
    let result_host = HostTensorShape::new(shape.result(), CubeClGraphTensorRole::MatrixResult)?;
    let result = empty_tensor(client, stage, result_host.dimensions())?;
    // result[batch, output] = sum over input of x[batch, input] * W[output, input], with an FP32
    // accumulator; the store rounds it once later. The operands are read as stored (BF16 or FP32),
    // except on the CPU test runtime, which multiplies FP32 copies of BF16 operands.
    if library_matmul::reads_stored(client, input.tensor().dtype)? {
        library_matmul::multiply(
            client,
            MatrixOperand::Stored(input.tensor()),
            MatrixOperand::Transposed(operand.stored.tensor()),
            &result,
        )?;
    } else {
        let input_host = HostTensorShape::new(shape.input(), CubeClGraphTensorRole::DenseInput)?;
        let wide_input = storage_data_type.widen_to_binary32(
            client,
            input.tensor(),
            input_host.dimensions(),
            stage,
        )?;
        library_matmul::multiply(
            client,
            MatrixOperand::Stored(&wide_input),
            MatrixOperand::Transposed(&operand.wide),
            &result,
        )?;
    }
    status.check_finite(client, &result, stage)?;
    parameters.projection_completed()?;
    Ok(WideProjection {
        compute_weight: operand.stored,
        result,
    })
}

/// Adds the rounded-in bias to the wide output projection, then performs the one prediction store.
#[cfg(test)]
pub(super) fn add_bias(
    client: &Client,
    shape: &DenseProjectionShape,
    projection: &TensorHandle,
    bias: &TensorHandle,
    storage_data_type: GraphStorageDataType,
) -> Result<ResidentTensor, CubeClGraphForwardError> {
    let bias_host = HostTensorShape::new(shape.bias(), CubeClGraphTensorRole::DenseBias)?;
    let stage = CubeClGraphStage::Prediction;
    let status = PassStatus::default();
    let compute_bias = storage_data_type.round_binary32_in_pass(
        client,
        &status,
        bias,
        bias_host.dimensions(),
        stage,
    )?;
    let wide_bias = storage_data_type.widen_to_binary32(
        client,
        &compute_bias,
        bias_host.dimensions(),
        stage,
    )?;
    let prediction = add_wide_bias(
        client,
        &status,
        shape,
        projection,
        &wide_bias,
        storage_data_type,
    );
    status.finish(client)?;
    prediction
}

/// Adds an already rounded-in and widened generation-owned bias before the prediction store.
pub(super) fn add_wide_bias(
    client: &Client,
    status: &PassStatus,
    shape: &DenseProjectionShape,
    projection: &TensorHandle,
    wide_bias: &TensorHandle,
    storage_data_type: GraphStorageDataType,
) -> Result<ResidentTensor, CubeClGraphForwardError> {
    let geometry = DenseDispatchGeometry::for_client(client, shape)?;
    let result_host = HostTensorShape::new(shape.result(), CubeClGraphTensorRole::MatrixResult)?;
    let stage = CubeClGraphStage::Prediction;
    let result = empty_tensor(client, stage, result_host.dimensions())?;
    dense_kernel::launch_bias_add(
        client,
        shape,
        geometry,
        projection.clone(),
        wide_bias.clone(),
        result.clone(),
    )?;
    status.check_finite(client, &result, stage)?;
    let prediction = storage_data_type.round_binary32_in_pass(
        client,
        status,
        &result,
        result_host.dimensions(),
        stage,
    )?;
    Ok(ResidentTensor::new(
        shape.result().clone(),
        prediction,
        storage_data_type,
    ))
}

/// Evaluates SiLU of the stored gate as wide binary32 scratch; it is never a declared store.
pub(super) fn silu(
    client: &Client,
    status: &PassStatus,
    gate_projection: &ResidentTensor,
) -> Result<ResidentTensor, CubeClGraphForwardError> {
    let storage_data_type = gate_projection.storage_data_type();
    let host = HostTensorShape::new(
        gate_projection.shape(),
        CubeClGraphTensorRole::GateProjection,
    )?;
    let wide_gate = storage_data_type.widen_to_binary32(
        client,
        gate_projection.tensor(),
        host.dimensions(),
        CubeClGraphStage::SiluGate,
    )?;
    let sigmoid = empty_tensor(client, CubeClGraphStage::SigmoidGate, host.dimensions())?;
    let silu = empty_tensor(client, CubeClGraphStage::SiluGate, host.dimensions())?;
    gated_kernel::launch_silu_forward(client, host.element_count(), &wide_gate, &sigmoid, &silu)?;
    status.check_finite(client, &sigmoid, CubeClGraphStage::SigmoidGate)?;
    status.check_finite(client, &silu, CubeClGraphStage::SiluGate)?;
    Ok(ResidentTensor::binary32(
        gate_projection.shape().clone(),
        silu,
    ))
}

/// Multiplies the stored up projection by the wide SiLU and performs the one gated store.
pub(super) fn swiglu(
    client: &Client,
    status: &PassStatus,
    up_projection: &ResidentTensor,
    silu_gate: &ResidentTensor,
) -> Result<ResidentTensor, CubeClGraphForwardError> {
    if up_projection.shape() != silu_gate.shape()
        || silu_gate.storage_data_type() != GraphStorageDataType::Binary32
    {
        return Err(CubeClGraphForwardError::RetainedStateMismatch);
    }
    let storage_data_type = up_projection.storage_data_type();
    let stage = CubeClGraphStage::GatedActivation;
    let host = HostTensorShape::new(up_projection.shape(), CubeClGraphTensorRole::UpProjection)?;
    let wide_up = storage_data_type.widen_to_binary32(
        client,
        up_projection.tensor(),
        host.dimensions(),
        stage,
    )?;
    let result = empty_tensor(client, stage, host.dimensions())?;
    gated_kernel::launch_swiglu_forward(
        client,
        host.element_count(),
        &wide_up,
        silu_gate.tensor(),
        &result,
    )?;
    status.check_finite(client, &result, stage)?;
    let gated = storage_data_type.round_binary32_in_pass(
        client,
        status,
        &result,
        host.dimensions(),
        stage,
    )?;
    Ok(ResidentTensor::new(
        up_projection.shape().clone(),
        gated,
        storage_data_type,
    ))
}

/// Adds two stored activations in binary32 and performs the one residual store.
pub(in crate::engine) fn residual(
    client: &Client,
    status: &PassStatus,
    residual_stream: &ResidentTensor,
    down_projection: &ResidentTensor,
) -> Result<ResidentTensor, CubeClGraphForwardError> {
    if residual_stream.shape() != down_projection.shape()
        || residual_stream.storage_data_type() != down_projection.storage_data_type()
    {
        return Err(CubeClGraphForwardError::RetainedStateMismatch);
    }
    let storage_data_type = residual_stream.storage_data_type();
    let stage = CubeClGraphStage::NextResidualStream;
    let host = HostTensorShape::new(
        residual_stream.shape(),
        CubeClGraphTensorRole::ResidualStream,
    )?;
    let wide_left = storage_data_type.widen_to_binary32(
        client,
        residual_stream.tensor(),
        host.dimensions(),
        stage,
    )?;
    let wide_right = storage_data_type.widen_to_binary32(
        client,
        down_projection.tensor(),
        host.dimensions(),
        stage,
    )?;
    let result = empty_tensor(client, stage, host.dimensions())?;
    residual_kernel::launch_forward(
        client,
        host.element_count(),
        &wide_left,
        &wide_right,
        &result,
    )?;
    status.check_finite(client, &result, stage)?;
    let stored = storage_data_type.round_binary32_in_pass(
        client,
        status,
        &result,
        host.dimensions(),
        stage,
    )?;
    Ok(ResidentTensor::new(
        residual_stream.shape().clone(),
        stored,
        storage_data_type,
    ))
}

pub(super) fn parameter<'registry>(
    parameters: &'registry CubeClParameterRegistry,
    canonical_name: &str,
    expected_shape: &TensorShape,
) -> Result<&'registry CubeClParameterRegistryEntry, CubeClGraphForwardError> {
    let mismatch = || CubeClGraphForwardError::ParameterRegistryMismatch {
        canonical_name: canonical_name.to_owned(),
    };
    let Some(entry) = parameters.get(canonical_name) else {
        return Err(mismatch());
    };
    if !entry.matches_binary32_shape(expected_shape) {
        return Err(mismatch());
    }
    Ok(entry)
}

pub(super) fn dense_shape(
    batch_size: i32,
    input_width: i32,
    output_width: i32,
) -> Result<DenseProjectionShape, CubeClGraphForwardError> {
    Ok(DenseProjectionShape::new(
        dimension(batch_size)?,
        dimension(input_width)?,
        dimension(output_width)?,
    )?)
}

pub(super) fn vector_shape(
    width: impl TryInto<u64>,
) -> Result<TensorShape, CubeClGraphForwardError> {
    let width = width
        .try_into()
        .map_err(|_| CubeClGraphForwardError::RetainedStateMismatch)?;
    TensorShape::new(&[width]).map_err(|_| CubeClGraphForwardError::RetainedStateMismatch)
}

pub(super) fn dimension(value: i32) -> Result<u64, CubeClGraphForwardError> {
    u64::try_from(value).map_err(|_| CubeClGraphForwardError::RetainedStateMismatch)
}
