//! CubeCL kernels and launch adapters for dense projection and bias addition.

use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;
use kamerton_contracts::v1::{DenseProjectionShape, DenseTensorRole};

use super::{DenseDispatchGeometry, host_dimension};
use crate::CubeClExecutionError;

#[cube(launch)]
fn dense_projection_kernel<Compute: Float>(
    input: &Tensor<Compute>,
    weight: &Tensor<Compute>,
    projection: &mut Tensor<Compute>,
    #[comptime] input_width: usize,
    #[comptime] output_width: usize,
) {
    let output_index = ABSOLUTE_POS;
    if output_index >= projection.len() {
        terminate!();
    }
    let batch_index = output_index / output_width;
    let output_feature = output_index % output_width;
    let input_base = batch_index * input_width;
    let weight_base = output_feature * input_width;
    let mut accumulator = 0.0_f32;
    for input_feature in 0..input_width {
        let input_value = f32::cast_from(input[input_base + input_feature]);
        let weight_value = f32::cast_from(weight[weight_base + input_feature]);
        let product = input_value * weight_value;
        accumulator += product;
    }
    projection[output_index] = Compute::cast_from(accumulator);
}

#[cube(launch)]
fn dense_bias_add_kernel<Compute: Float>(
    projection: &Tensor<Compute>,
    bias: &Tensor<Compute>,
    result: &mut Tensor<Compute>,
    #[comptime] output_width: usize,
) {
    let output_index = ABSOLUTE_POS;
    if output_index >= result.len() {
        terminate!();
    }
    let output_feature = output_index % output_width;
    let projection_value = f32::cast_from(projection[output_index]);
    let bias_value = f32::cast_from(bias[output_feature]);
    result[output_index] = Compute::cast_from(projection_value + bias_value);
}

pub(crate) fn launch_projection(
    client: &Client,
    shape: &DenseProjectionShape,
    geometry: DenseDispatchGeometry,
    input: TensorHandle,
    weight: TensorHandle,
    projection: TensorHandle,
) -> Result<(), CubeClExecutionError> {
    launch_projection_for::<f32>(client, shape, geometry, input, weight, projection)
}

fn launch_projection_for<Compute>(
    client: &Client,
    shape: &DenseProjectionShape,
    geometry: DenseDispatchGeometry,
    input: TensorHandle,
    weight: TensorHandle,
    projection: TensorHandle,
) -> Result<(), CubeClExecutionError>
where
    Compute: Float + CubeElement,
{
    let input_width = host_dimension(DenseTensorRole::Input, shape.input_width())?;
    let output_width = host_dimension(DenseTensorRole::Result, shape.output_width())?;
    dense_projection_kernel::launch::<Compute>(
        client,
        CubeCount::Static(geometry.cube_count_x(), 1, 1),
        CubeDim::new_1d(geometry.cube_dimension_x()),
        input.into_arg(),
        weight.into_arg(),
        projection.into_arg(),
        input_width,
        output_width,
    );
    flush(client, "projection flush")
}

pub(crate) fn launch_bias_add(
    client: &Client,
    shape: &DenseProjectionShape,
    geometry: DenseDispatchGeometry,
    projection: TensorHandle,
    bias: TensorHandle,
    result: TensorHandle,
) -> Result<(), CubeClExecutionError> {
    launch_bias_add_for::<f32>(client, shape, geometry, projection, bias, result)
}

fn launch_bias_add_for<Compute>(
    client: &Client,
    shape: &DenseProjectionShape,
    geometry: DenseDispatchGeometry,
    projection: TensorHandle,
    bias: TensorHandle,
    result: TensorHandle,
) -> Result<(), CubeClExecutionError>
where
    Compute: Float + CubeElement,
{
    let output_width = host_dimension(DenseTensorRole::Result, shape.output_width())?;
    dense_bias_add_kernel::launch::<Compute>(
        client,
        CubeCount::Static(geometry.cube_count_x(), 1, 1),
        CubeDim::new_1d(geometry.cube_dimension_x()),
        projection.into_arg(),
        bias.into_arg(),
        result.into_arg(),
        output_width,
    );
    flush(client, "bias-add flush")
}

fn flush(client: &Client, operation: &'static str) -> Result<(), CubeClExecutionError> {
    client
        .flush()
        .map_err(|error| CubeClExecutionError::Runtime {
            operation,
            detail: error.to_string(),
        })
}

#[cfg(test)]
mod when_projection_ir_is_defined {
    use cubecl::{
        frontend::{BufferCompilationArg, TensorCompilationArg, TensorMetaCompilationArg},
        ir::{
            FastMath,
            dialect::{
                OperationPtrExt,
                math::{FAddOp, FMulOp, FmaOp},
            },
            pliron::graph::walkers::{
                WALKCONFIG_PREORDER_FORWARD, uninterruptible::immutable::walk_op,
            },
            prelude::{IRNode, Op},
        },
    };

    use super::*;

    #[derive(Default)]
    struct ArithmeticObservations {
        binary32_add_count: usize,
        binary32_multiply_count: usize,
        fused_multiply_add_count: usize,
    }

    #[test]
    fn should_describe_only_the_pre_optimizer_frontend_operations() {
        // Given: the exact generated frontend definition used by the CPU execution tests.
        let client = cubecl::Device::Cpu(cubecl::cpu::CpuDevice).client();
        let compilation_argument = TensorCompilationArg {
            meta: TensorMetaCompilationArg { len: (), rank: () },
            buffer: BufferCompilationArg { inplace: None },
        };
        let kernel = dense_projection_kernel::DenseProjectionKernel::<f32>::new(
            KernelSettings::new(
                *CubeDim::new_1d(64),
                ExecutionMode::Checked,
                AddressType::U32,
            ),
            client.properties_shared(),
            client.target_properties_shared(),
            compilation_argument.clone(),
            compilation_argument.clone(),
            compilation_argument,
            2,
            3,
        );

        // When: the macro-generated kernel is lowered to CubeCL frontend IR.
        let definition = kernel.define();
        let mut observations = ArithmeticObservations::default();
        observe_operations(&definition.body, &mut observations);

        // Then: the frontend is Mul/Add without markers; this does NOT attest executed contraction
        // or constitute stable-stack qualification.
        // Neither frontend IR nor compiler source attests executed HIP contraction. The CPU discriminator
        // separately checks the post-optimizer result without crossing the projection store.
        assert_eq!(observations.binary32_multiply_count, 1);
        assert_eq!(observations.binary32_add_count, 1);
        assert_eq!(observations.fused_multiply_add_count, 0);
        assert!(
            !definition
                .body
                .state()
                .modes
                .fp_math_mode
                .contains(FastMath::AllowContraction)
        );
        assert!(
            !definition
                .body
                .state()
                .modes
                .fp_math_mode
                .contains(FastMath::AllowTransform)
        );
    }

    fn observe_operations(scope: &Scope, observations: &mut ArithmeticObservations) {
        let context = scope.ctx();
        let module = scope.state().module.get_operation();
        walk_op(
            context,
            observations,
            &WALKCONFIG_PREORDER_FORWARD,
            module,
            |context, observations, node| {
                let IRNode::Operation(operation) = node else {
                    return;
                };
                if operation.is_op::<FAddOp>(context) {
                    observations.binary32_add_count += 1;
                } else if operation.is_op::<FMulOp>(context) {
                    observations.binary32_multiply_count += 1;
                } else if operation.is_op::<FmaOp>(context) {
                    observations.fused_multiply_add_count += 1;
                }
            },
        );
    }
}
