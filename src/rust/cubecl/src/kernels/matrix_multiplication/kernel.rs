//! Project-owned CubeCL kernel for rank-two matrix multiplication.

use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;

use crate::graph_support::{GraphDispatchGeometry, flush};
use crate::{CubeClGraphError, CubeClGraphStage};

#[cube(launch)]
fn matrix_multiplication_kernel(
    left: &Tensor<f32>,
    right: &Tensor<f32>,
    result: &mut Tensor<f32>,
    #[comptime] shared_dimension: usize,
    #[comptime] output_columns: usize,
) {
    let result_index = ABSOLUTE_POS;
    if result_index >= result.len() {
        terminate!();
    }
    let output_row = result_index / output_columns;
    let output_column = result_index % output_columns;
    let left_base = output_row * shared_dimension;
    let mut accumulator = 0.0_f32;
    for shared_index in 0..shared_dimension {
        let left_value = left[left_base + shared_index];
        let right_value = right[shared_index * output_columns + output_column];
        let product = left_value * right_value;
        accumulator += product;
    }
    result[result_index] = accumulator;
}

pub(super) fn launch(
    client: &Client,
    result_element_count: usize,
    shared_dimension: usize,
    output_columns: usize,
    left: &TensorHandle,
    right: &TensorHandle,
    result: &TensorHandle,
) -> Result<(), CubeClGraphError> {
    let stage = CubeClGraphStage::MatrixMultiplicationResult;
    let geometry = GraphDispatchGeometry::for_stage(client, stage, result_element_count)?;
    matrix_multiplication_kernel::launch(
        client,
        geometry.cube_count(),
        geometry.cube_dimension(),
        left.clone().into_arg(),
        right.clone().into_arg(),
        result.clone().into_arg(),
        shared_dimension,
        output_columns,
    );
    flush(client, "matrix-multiplication result flush")
}
