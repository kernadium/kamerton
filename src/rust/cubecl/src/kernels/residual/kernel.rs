//! Project-owned CubeCL kernels for residual forward and backward.

use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;

use crate::graph_support::{GraphDispatchGeometry, flush};
use crate::{CubeClGraphError, CubeClGraphStage};

#[cube(launch)]
fn residual_forward_kernel<Storage: Float>(
    residual_stream: &Tensor<Storage>,
    down_projection: &Tensor<Storage>,
    next_residual_stream: &mut Tensor<Storage>,
) {
    let element_index = ABSOLUTE_POS;
    if element_index >= next_residual_stream.len() {
        terminate!();
    }
    let residual = f32::cast_from(residual_stream[element_index]);
    let down = f32::cast_from(down_projection[element_index]);
    next_residual_stream[element_index] = Storage::cast_from(residual + down);
}

#[cube(launch)]
fn residual_backward_kernel<Storage: Float>(
    result_gradient: &Tensor<Storage>,
    residual_stream_gradient: &mut Tensor<Storage>,
    down_projection_gradient: &mut Tensor<Storage>,
) {
    let element_index = ABSOLUTE_POS;
    if element_index >= residual_stream_gradient.len() {
        terminate!();
    }
    let gradient = result_gradient[element_index];
    residual_stream_gradient[element_index] = gradient;
    down_projection_gradient[element_index] = gradient;
}

pub(crate) fn launch_forward(
    client: &Client,
    element_count: usize,
    residual_stream: &TensorHandle,
    down_projection: &TensorHandle,
    result: &TensorHandle,
) -> Result<(), CubeClGraphError> {
    launch_forward_for::<f32>(
        client,
        element_count,
        residual_stream,
        down_projection,
        result,
    )
}

fn launch_forward_for<Storage>(
    client: &Client,
    element_count: usize,
    residual_stream: &TensorHandle,
    down_projection: &TensorHandle,
    result: &TensorHandle,
) -> Result<(), CubeClGraphError>
where
    Storage: Float + CubeElement,
{
    let geometry = GraphDispatchGeometry::for_stage(
        client,
        CubeClGraphStage::NextResidualStream,
        element_count,
    )?;
    residual_forward_kernel::launch::<Storage>(
        client,
        geometry.cube_count(),
        geometry.cube_dimension(),
        residual_stream.clone().into_arg(),
        down_projection.clone().into_arg(),
        result.clone().into_arg(),
    );
    flush(client, "residual forward flush")
}

pub(crate) fn launch_backward(
    client: &Client,
    element_count: usize,
    result_gradient: &TensorHandle,
    residual_gradient: &TensorHandle,
    down_gradient: &TensorHandle,
) -> Result<(), CubeClGraphError> {
    launch_backward_for::<f32>(
        client,
        element_count,
        result_gradient,
        residual_gradient,
        down_gradient,
    )
}

fn launch_backward_for<Storage>(
    client: &Client,
    element_count: usize,
    result_gradient: &TensorHandle,
    residual_gradient: &TensorHandle,
    down_gradient: &TensorHandle,
) -> Result<(), CubeClGraphError>
where
    Storage: Float + CubeElement,
{
    let geometry = GraphDispatchGeometry::for_stage(
        client,
        CubeClGraphStage::ResidualStreamGradient,
        element_count,
    )?;
    residual_backward_kernel::launch::<Storage>(
        client,
        geometry.cube_count(),
        geometry.cube_dimension(),
        result_gradient.clone().into_arg(),
        residual_gradient.clone().into_arg(),
        down_gradient.clone().into_arg(),
    );
    flush(client, "residual backward flush")
}
