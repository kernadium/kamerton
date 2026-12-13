//! Device-tensor reverse operations composed from the existing rust_cubecl kernel launch adapters.

use cubecl::prelude::Client;
use cubecl::std::tensor::TensorHandle;
use kamerton_contracts::v1::{DenseProjectionShape, TensorShape};

use crate::dense_backward::{DenseBackwardHostDimensions, kernel as dense_kernel};
use crate::graph_support::{PassStatus, empty_tensor};
use crate::host_boundary::{HostTensorShape, RankTwoHostShape};
use crate::residual::kernel as residual_kernel;
use crate::silu_swiglu::kernel as gated_kernel;
use crate::{CubeClGraphStage, CubeClGraphTensorRole};

use super::super::forward_state::ResidentTensor;
use super::super::graph_storage::GraphStorageDataType;
use super::super::{
    CubeClActivationCache, CubeClGraphBackwardError, CubeClParameterRegistry,
    CubeClParameterRegistryEntry,
};

/// Consumes exactly the next retained forward record before its reverse operation.
pub(super) fn consume_cache(
    cache: &mut CubeClActivationCache,
    expected_identity: &str,
) -> Result<(), CubeClGraphBackwardError> {
    if cache.consume(expected_identity) {
        Ok(())
    } else {
        Err(CubeClGraphBackwardError::RetainedStateMismatch)
    }
}

pub(super) struct ProjectionGradients {
    pub(super) input: ResidentTensor,
    pub(super) weight: ResidentTensor,
    pub(super) bias: Option<ResidentTensor>,
}

/// Sums the widened stored output gradient over the batch into the one binary32 bias store.
pub(super) fn bias_gradient(
    client: &Client,
    status: &PassStatus,
    result_gradient: &ResidentTensor,
    shape: &DenseProjectionShape,
) -> Result<ResidentTensor, CubeClGraphBackwardError> {
    if result_gradient.shape() != shape.result() {
        return Err(CubeClGraphBackwardError::RetainedStateMismatch);
    }
    let dimensions = DenseBackwardHostDimensions::new(shape)?;
    let stage = CubeClGraphStage::DenseBiasGradient;
    let result_host = HostTensorShape::new(shape.result(), CubeClGraphTensorRole::ResultGradient)?;
    let wide_result_gradient = result_gradient.storage_data_type().widen_to_binary32(
        client,
        result_gradient.tensor(),
        result_host.dimensions(),
        stage,
    )?;
    let bias_host = HostTensorShape::new(shape.bias(), CubeClGraphTensorRole::DenseBias)?;
    let bias_gradient = empty_tensor(client, stage, bias_host.dimensions())?;
    dense_kernel::launch_bias_gradient(client, dimensions, &wide_result_gradient, &bias_gradient)?;
    checked_resident(client, status, shape.bias(), bias_gradient, stage)
}

/// Routes one stored residual gradient to the bypass and the down projection unchanged.
pub(super) fn residual_backward(
    client: &Client,
    status: &PassStatus,
    result_gradient: &ResidentTensor,
) -> Result<(ResidentTensor, ResidentTensor), CubeClGraphBackwardError> {
    let storage_data_type = result_gradient.storage_data_type();
    let host = RankTwoHostShape::new(
        result_gradient.shape(),
        CubeClGraphTensorRole::ResultGradient,
    )?;
    let dimensions = host.matrix_dimensions();
    let wide_result_gradient = storage_data_type.widen_to_binary32(
        client,
        result_gradient.tensor(),
        &dimensions,
        CubeClGraphStage::ResidualStreamGradient,
    )?;
    let residual_gradient = empty_tensor(
        client,
        CubeClGraphStage::ResidualStreamGradient,
        &dimensions,
    )?;
    let down_gradient = empty_tensor(
        client,
        CubeClGraphStage::DownProjectionGradient,
        &dimensions,
    )?;
    residual_kernel::launch_backward(
        client,
        host.element_count(),
        &wide_result_gradient,
        &residual_gradient,
        &down_gradient,
    )?;
    Ok((
        stored_resident(
            client,
            status,
            result_gradient.shape(),
            &residual_gradient,
            CubeClGraphStage::ResidualStreamGradient,
            storage_data_type,
        )?,
        stored_resident(
            client,
            status,
            result_gradient.shape(),
            &down_gradient,
            CubeClGraphStage::DownProjectionGradient,
            storage_data_type,
        )?,
    ))
}

pub(super) struct GatedGradients {
    pub(super) up_projection: ResidentTensor,
    pub(super) gate_projection: ResidentTensor,
}

/// Reverses SwiGLU from the stored up and gate projections and the wide SiLU scratch.
///
/// Both activation gradients are evaluated in binary32 and stored once; the SiLU gradient is wide
/// scratch and never a declared store (NUMERICS-001 `swiglu_backward`).
pub(super) fn gated_backward(
    client: &Client,
    status: &PassStatus,
    up_projection: &ResidentTensor,
    gate_projection: &ResidentTensor,
    silu_gate: &ResidentTensor,
    result_gradient: &ResidentTensor,
) -> Result<GatedGradients, CubeClGraphBackwardError> {
    let storage_data_type = up_projection.storage_data_type();
    if up_projection.shape() != silu_gate.shape()
        || up_projection.shape() != result_gradient.shape()
        || up_projection.shape() != gate_projection.shape()
        || silu_gate.storage_data_type() != GraphStorageDataType::Binary32
        || gate_projection.storage_data_type() != storage_data_type
        || result_gradient.storage_data_type() != storage_data_type
    {
        return Err(CubeClGraphBackwardError::RetainedStateMismatch);
    }
    let host = HostTensorShape::new(up_projection.shape(), CubeClGraphTensorRole::UpProjection)?;
    let widen = |tensor: &ResidentTensor, stage| {
        storage_data_type.widen_to_binary32(client, tensor.tensor(), host.dimensions(), stage)
    };
    let wide_up = widen(up_projection, CubeClGraphStage::UpProjectionGradient)?;
    let wide_gate = widen(gate_projection, CubeClGraphStage::GateProjectionGradient)?;
    let wide_result_gradient = widen(result_gradient, CubeClGraphStage::UpProjectionGradient)?;
    let up_gradient = empty_tensor(
        client,
        CubeClGraphStage::UpProjectionGradient,
        host.dimensions(),
    )?;
    let silu_gradient = empty_tensor(
        client,
        CubeClGraphStage::SiluGateGradient,
        host.dimensions(),
    )?;
    gated_kernel::launch_swiglu_backward(
        client,
        host.element_count(),
        &wide_up,
        silu_gate.tensor(),
        &wide_result_gradient,
        &up_gradient,
        &silu_gradient,
    )?;
    status.check_finite(client, &silu_gradient, CubeClGraphStage::SiluGateGradient)?;
    let gate_gradient = empty_tensor(
        client,
        CubeClGraphStage::GateProjectionGradient,
        host.dimensions(),
    )?;
    gated_kernel::launch_silu_backward(
        client,
        host.element_count(),
        &wide_gate,
        &silu_gradient,
        &gate_gradient,
    )?;
    Ok(GatedGradients {
        up_projection: stored_resident(
            client,
            status,
            up_projection.shape(),
            &up_gradient,
            CubeClGraphStage::UpProjectionGradient,
            storage_data_type,
        )?,
        gate_projection: stored_resident(
            client,
            status,
            gate_projection.shape(),
            &gate_gradient,
            CubeClGraphStage::GateProjectionGradient,
            storage_data_type,
        )?,
    })
}

/// Adds two stored activation gradients in binary32 and performs the one sum store.
pub(super) fn add_gradients(
    client: &Client,
    status: &PassStatus,
    left: &ResidentTensor,
    right: &ResidentTensor,
    stage: CubeClGraphStage,
) -> Result<ResidentTensor, CubeClGraphBackwardError> {
    if left.shape() != right.shape() || left.storage_data_type() != right.storage_data_type() {
        return Err(CubeClGraphBackwardError::RetainedStateMismatch);
    }
    let storage_data_type = left.storage_data_type();
    let host = HostTensorShape::new(left.shape(), CubeClGraphTensorRole::ResultGradient)?;
    let wide_left =
        storage_data_type.widen_to_binary32(client, left.tensor(), host.dimensions(), stage)?;
    let wide_right =
        storage_data_type.widen_to_binary32(client, right.tensor(), host.dimensions(), stage)?;
    let result = empty_tensor(client, stage, host.dimensions())?;
    residual_kernel::launch_forward(
        client,
        host.element_count(),
        &wide_left,
        &wide_right,
        &result,
    )?;
    stored_resident(
        client,
        status,
        left.shape(),
        &result,
        stage,
        storage_data_type,
    )
}

/// Reads one gradient to the host; the pass's earlier checks are read first, so a failed one is
/// reported before this read.
pub(super) fn publish_gradient(
    client: &Client,
    status: &PassStatus,
    gradient: &ResidentTensor,
    stage: CubeClGraphStage,
) -> Result<Box<[f32]>, CubeClGraphBackwardError> {
    status.read_launched(client)?;
    let host = HostTensorShape::new(gradient.shape(), CubeClGraphTensorRole::ResultGradient)?;
    let values = gradient.storage_data_type().read_as_binary32(
        client,
        gradient.tensor(),
        host.dimensions(),
        stage,
    )?;
    Ok(values.into_boxed_slice())
}

pub(super) fn parameter<'registry>(
    parameters: &'registry CubeClParameterRegistry,
    canonical_name: &str,
    expected_shape: &TensorShape,
) -> Result<&'registry CubeClParameterRegistryEntry, CubeClGraphBackwardError> {
    let mismatch = || CubeClGraphBackwardError::ParameterRegistryMismatch {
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

pub(super) fn checked_resident(
    client: &Client,
    status: &PassStatus,
    shape: &TensorShape,
    tensor: TensorHandle,
    stage: CubeClGraphStage,
) -> Result<ResidentTensor, CubeClGraphBackwardError> {
    status.check_finite(client, &tensor, stage)?;
    Ok(ResidentTensor::binary32(shape.clone(), tensor))
}

/// Validates one binary32 activation-gradient result and performs its declared store.
fn stored_resident(
    client: &Client,
    status: &PassStatus,
    shape: &TensorShape,
    tensor: &TensorHandle,
    stage: CubeClGraphStage,
    storage_data_type: GraphStorageDataType,
) -> Result<ResidentTensor, CubeClGraphBackwardError> {
    status.check_finite(client, tensor, stage)?;
    let host = HostTensorShape::new(shape, CubeClGraphTensorRole::ResultGradient)?;
    let stored = storage_data_type.round_binary32_in_pass(
        client,
        status,
        tensor,
        host.dimensions(),
        stage,
    )?;
    Ok(ResidentTensor::new(
        shape.clone(),
        stored,
        storage_data_type,
    ))
}
