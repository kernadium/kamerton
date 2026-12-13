//! Fixed, atomics-free CubeK graph reductions; means divide only after the full fp32 sum.

use cubecl::config::autotune::AutotuneLevel;
use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;
use cubek::reduce::components::instructions::ReduceOperationConfig;
use cubek::reduce::launch::{RoutineStrategy, VectorizationStrategy, generate_vector_size};
use cubek::reduce::routines::{BlueprintStrategy, CubeBlueprint};
use cubek::reduce::{BoundChecks, IdleMode, ReduceDtypes, ReduceStrategy, VectorizationMode};

use super::{GraphDispatchGeometry, empty_tensor, flush};
use crate::{CubeClGraphError, CubeClGraphStage};

const MAXIMUM_TREE_UNITS: usize = 256;

#[cfg(test)]
#[path = "reduction/when_loss_rows_are_reduced_tests.rs"]
mod when_loss_rows_are_reduced_tests;

#[cfg(test)]
#[path = "reduction/when_column_sums_are_reduced_tests.rs"]
mod when_column_sums_are_reduced_tests;

/// Reduces contiguous rows without changing the owning handles, including their byte offsets.
pub(crate) fn sum_rows(
    client: &Client,
    stage: CubeClGraphStage,
    shape: [usize; 2],
    input: &TensorHandle,
    output: &TensorHandle,
) -> Result<(), CubeClGraphError> {
    reduce_axis(
        client,
        stage,
        shape,
        input,
        output,
        1,
        ReduceOperationConfig::Sum,
    )
}

pub(crate) fn maximum_rows(
    client: &Client,
    stage: CubeClGraphStage,
    shape: [usize; 2],
    input: &TensorHandle,
    output: &TensorHandle,
) -> Result<(), CubeClGraphError> {
    reduce_axis(
        client,
        stage,
        shape,
        input,
        output,
        1,
        ReduceOperationConfig::Max,
    )
}

/// Sums batch rows independently for each feature without transposing their storage.
pub(crate) fn sum_columns(
    client: &Client,
    stage: CubeClGraphStage,
    shape: [usize; 2],
    input: &TensorHandle,
    output: &TensorHandle,
) -> Result<(), CubeClGraphError> {
    reduce_axis(
        client,
        stage,
        shape,
        input,
        output,
        0,
        ReduceOperationConfig::Sum,
    )
}

/// Returns private fp32 sums for the caller to retain through its original completion boundary.
pub(crate) fn mean_rows(
    client: &Client,
    stage: CubeClGraphStage,
    shape: [usize; 2],
    input: &TensorHandle,
    output: &TensorHandle,
    flush_operation: &'static str,
) -> Result<TensorHandle, CubeClGraphError> {
    let sums = empty_tensor(client, stage, &[shape[0]])?;
    sum_rows(client, stage, shape, input, &sums)?;
    let geometry = GraphDispatchGeometry::for_stage(client, stage, shape[0])?;
    divide_sum_kernel::launch(
        client,
        geometry.cube_count(),
        geometry.cube_dimension(),
        sums.clone().into_arg(),
        output.clone().into_arg(),
        shape[1],
    );
    // Do not use CubeK Mean: an overflowing sum must remain nonfinite after division.
    flush(client, flush_operation)?;
    Ok(sums)
}

#[cube(launch)]
fn divide_sum_kernel(sum: &Tensor<f32>, mean: &mut Tensor<f32>, #[comptime] width: usize) {
    let row = ABSOLUTE_POS;
    if row >= mean.len() {
        terminate!();
    }
    mean[row] = sum[row] / width as f32;
}

fn reduce_axis(
    client: &Client,
    stage: CubeClGraphStage,
    shape: [usize; 2],
    input: &TensorHandle,
    output: &TensorHandle,
    axis: usize,
    operation: ReduceOperationConfig,
) -> Result<(), CubeClGraphError> {
    let input =
        TensorHandle::new_contiguous(shape.to_vec(), input.handle.clone(), input.dtype).binding();
    let mut output_shape = shape;
    output_shape[axis] = 1;
    let output =
        TensorHandle::new_contiguous(output_shape.to_vec(), output.handle.clone(), output.dtype)
            .binding();
    let strategy = fixed_strategy(client, stage, &input, &output, axis, &operation)?;
    cubek::reduce::reduce(
        client,
        input,
        output,
        axis,
        strategy,
        operation,
        ReduceDtypes {
            input: f32::elem_type_native(),
            output: f32::elem_type_native(),
            accumulation: f32::elem_type_native(),
        },
    )
    .map_err(|error| CubeClGraphError::Runtime {
        operation: stage.identifier(),
        detail: error.to_string(),
    })
}

fn fixed_strategy(
    client: &Client,
    stage: CubeClGraphStage,
    input: &TensorBinding,
    output: &TensorBinding,
    axis: usize,
    operation: &ReduceOperationConfig,
) -> Result<ReduceStrategy, CubeClGraphError> {
    let vectorization = VectorizationStrategy {
        parallel_output_vectorization: false,
    };
    let mode = if input.strides[axis] == 1 {
        VectorizationMode::Parallel
    } else {
        VectorizationMode::Perpendicular
    };
    let (input_vector_size, _) = generate_vector_size(
        client,
        input,
        output,
        axis,
        f32::elem_type_native(),
        mode,
        &vectorization,
    );
    let hardware = &client.properties().hardware;
    let shared_bytes =
        operation.shared_memory_bytes_per_accumulator(size_of::<f32>(), input_vector_size);
    let work = match mode {
        VectorizationMode::Parallel => input.shape[axis].div_ceil(input_vector_size),
        VectorizationMode::Perpendicular => input.shape[axis],
    };
    let limit = (hardware.max_units_per_cube.min(hardware.max_cube_dim.0) as usize)
        .min(hardware.max_shared_memory_size / shared_bytes)
        .min(work)
        .min(MAXIMUM_TREE_UNITS);
    if limit == 0 {
        return Err(CubeClGraphError::Runtime {
            operation: stage.identifier(),
            detail: "selected client cannot admit one loss-reduction shared accumulator".to_owned(),
        });
    }
    let units = 1_usize << limit.ilog2();
    Ok(ReduceStrategy {
        routine: RoutineStrategy::Cube(BlueprintStrategy::Forced(
            CubeBlueprint {
                cube_idle: IdleMode::Terminate,
                bound_checks: BoundChecks::Branch,
                num_shared_accumulators: units,
                use_planes: false,
            },
            CubeDim::new_1d(units as u32),
        )),
        vectorization,
        // This direct forced launch never invokes an autotuner; keep bounds fast paths off.
        autotune_level: AutotuneLevel::Minimal,
    })
}
