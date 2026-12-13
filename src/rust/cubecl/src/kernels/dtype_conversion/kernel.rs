//! Project-owned CubeCL kernel for direct logical-view projection.

use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;

use crate::graph_support::{GraphDispatchGeometry, flush};
use crate::{CubeClGraphError, CubeClGraphStage};

#[cube(launch)]
fn dtype_conversion_projection_kernel(source: &Tensor<f32>, result: &mut Tensor<f32>) {
    let logical_index = ABSOLUTE_POS;
    if logical_index >= result.len() {
        terminate!();
    }
    let mut remainder = logical_index;
    let mut source_index = 0_usize;
    for axis in 0..source.rank() {
        let logical_stride = result.stride(axis);
        let coordinate = remainder / logical_stride;
        remainder %= logical_stride;
        source_index += coordinate * source.stride(axis);
    }
    result[logical_index] = source[source_index];
}

pub(super) fn launch(
    client: &Client,
    element_count: usize,
    source: &TensorHandle,
    result: &TensorHandle,
) -> Result<(), CubeClGraphError> {
    let stage = CubeClGraphStage::DTypeConversionResult;
    let geometry = GraphDispatchGeometry::for_stage(client, stage, element_count)?;
    dtype_conversion_projection_kernel::launch(
        client,
        geometry.cube_count(),
        geometry.cube_dimension(),
        source.clone().into_arg(),
        result.clone().into_arg(),
    );
    flush(client, "dtype-conversion result flush")
}
