//! One compound SwiGLU output store and direct adjoints over the shared Burn model.

use burn::backend::autodiff::{
    Autodiff,
    checkpoint::strategy::CheckpointStrategy,
    grads::Gradients,
    ops::{Backward, Ops, OpsKind, binary},
};
use burn::backend::{
    Backend, Dispatch, Flex, TensorMetadata, backend_extension, tensor::FloatTensor,
};
use burn::tensor::{DType, FloatDType, Tensor};
#[cfg(feature = "rocm")]
use burn_cubecl::CubeBackend;

#[cfg_attr(feature = "rocm", backend_extension(Cube, Flex, Autodiff))]
#[cfg_attr(not(feature = "rocm"), backend_extension(Flex, Autodiff))]
trait StoredSwiGluBackend: Backend {
    fn stored_swiglu(
        up_projection: FloatTensor<Self>,
        gate_projection: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        stored_gated_activation::<Self>(up_projection, gate_projection)
    }

    fn cached_swiglu(
        _up_projection: FloatTensor<Self>,
        _gate_projection: FloatTensor<Self>,
        output: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        output
    }
}

fn stored_gated_activation<BackendType: Backend>(
    up_projection: FloatTensor<BackendType>,
    gate_projection: FloatTensor<BackendType>,
) -> FloatTensor<BackendType> {
    let storage_dtype = if up_projection.dtype() == DType::BF16 {
        FloatDType::BF16
    } else {
        FloatDType::F32
    };
    let up_projection = BackendType::float_cast(up_projection, FloatDType::F32);
    let gate_projection = BackendType::float_cast(gate_projection, FloatDType::F32);
    // GRAPH-001 SwiGLU: gated_activation = up_projection *
    // (gate_projection * sigmoid(gate_projection)); NUMERICS-001 stores only the compound result.
    let silu = BackendType::float_mul(
        gate_projection.clone(),
        BackendType::sigmoid(gate_projection),
    );
    let gated_activation = BackendType::float_mul(up_projection, silu);
    BackendType::float_cast(gated_activation, storage_dtype)
}

#[cfg(feature = "rocm")]
impl StoredSwiGluBackend for CubeBackend {}

impl StoredSwiGluBackend for Flex {}

#[cfg(feature = "fusion")]
impl<BackendType> StoredSwiGluBackend for burn_fusion::Fusion<BackendType> where
    BackendType: burn_fusion::FusionBackend
{
}

mod adjoint;

impl<Base, Strategy> StoredSwiGluBackend for Autodiff<Base, Strategy>
where
    Base: Backend + StoredSwiGluBackend,
    Strategy: CheckpointStrategy,
{
    fn stored_swiglu(
        up_projection: FloatTensor<Self>,
        gate_projection: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        adjoint::bind::<Base, Strategy>(up_projection, gate_projection, None)
    }

    fn cached_swiglu(
        up_projection: FloatTensor<Self>,
        gate_projection: FloatTensor<Self>,
        output: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        adjoint::bind::<Base, Strategy>(
            up_projection,
            gate_projection,
            Some(output.into_primitive()),
        )
    }
}

fn up_projection_gradient<BackendType: Backend>(
    gradient: FloatTensor<BackendType>,
    gate_projection: FloatTensor<BackendType>,
) -> FloatTensor<BackendType> {
    let storage_dtype = if gate_projection.dtype() == DType::BF16 {
        FloatDType::BF16
    } else {
        FloatDType::F32
    };
    let gradient = BackendType::float_cast(gradient, FloatDType::F32);
    let gate = BackendType::float_cast(gate_projection, FloatDType::F32);
    // GRAPH-001 reverse: d_up = d_result * (gate * sigmoid(gate)), then one storage cast.
    let silu = BackendType::float_mul(gate.clone(), BackendType::sigmoid(gate));
    let result = BackendType::float_mul(gradient, silu);
    BackendType::float_cast(result, storage_dtype)
}

fn gate_projection_gradient<BackendType: Backend>(
    gradient: FloatTensor<BackendType>,
    up_projection: FloatTensor<BackendType>,
    gate_projection: FloatTensor<BackendType>,
) -> FloatTensor<BackendType> {
    let storage_dtype = if gate_projection.dtype() == DType::BF16 {
        FloatDType::BF16
    } else {
        FloatDType::F32
    };
    let gradient = BackendType::float_cast(gradient, FloatDType::F32);
    let up_projection = BackendType::float_cast(up_projection, FloatDType::F32);
    let gate_projection = BackendType::float_cast(gate_projection, FloatDType::F32);
    let sigmoid_gate = BackendType::sigmoid(gate_projection.clone());
    let one_minus_sigmoid =
        BackendType::float_add_scalar(BackendType::float_neg(sigmoid_gate.clone()), 1.0_f32.into());
    // GRAPH-001 reverse: d_gate = (d_result * up) *
    // (sigmoid_gate + (gate * sigmoid_gate) * (1 - sigmoid_gate)); keep this association.
    let derivative_correction = BackendType::float_mul(
        BackendType::float_mul(gate_projection, sigmoid_gate.clone()),
        one_minus_sigmoid,
    );
    let silu_derivative = BackendType::float_add(sigmoid_gate, derivative_correction);
    let result = BackendType::float_mul(
        BackendType::float_mul(gradient, up_projection),
        silu_derivative,
    );
    BackendType::float_cast(result, storage_dtype)
}

/// Evaluates internal SiLU in FP32 and stores only the compound gated activation.
pub(super) fn activate_stored(up_projection: Tensor<2>, gate_projection: Tensor<2>) -> Tensor<2> {
    Tensor::from_dispatch(<Dispatch as StoredSwiGluBackend>::stored_swiglu(
        up_projection.into_dispatch(),
        gate_projection.into_dispatch(),
    ))
}

pub(super) fn restore_swiglu(
    up_projection: Tensor<2>,
    gate_projection: Tensor<2>,
    output: Tensor<2>,
) -> Tensor<2> {
    Tensor::from_dispatch(<Dispatch as StoredSwiGluBackend>::cached_swiglu(
        up_projection.into_dispatch(),
        gate_projection.into_dispatch(),
        output.into_dispatch(),
    ))
}

#[cfg(test)]
mod when_compound_swiglu_is_executed_tests;
