//! Pinned native unary adjoints, registered with actual cached output and input state.

use burn::backend::autodiff::{
    Autodiff,
    checkpoint::{base::Checkpointer, strategy::CheckpointStrategy},
    grads::Gradients,
    ops::{Backward, Ops, OpsKind, unary},
};
use burn::backend::{Backend, TensorMetadata, tensor::FloatTensor};

use super::UnaryKind;

#[derive(Debug)]
struct CachedUnary;

impl<Base: Backend> Backward<Base, 1> for CachedUnary {
    type State = (FloatTensor<Base>, UnaryKind);

    fn backward(
        self,
        operations: Ops<Self::State, 1>,
        gradients: &mut Gradients,
        _checkpointer: &mut Checkpointer,
    ) {
        let (input, kind) = operations.state;
        unary::<Base, _>(operations.parents, operations.node, gradients, |gradient| {
            adjoint::<Base>(input, kind, gradient)
        });
    }
}

fn adjoint<Base: Backend>(
    input: FloatTensor<Base>,
    kind: UnaryKind,
    gradient: FloatTensor<Base>,
) -> FloatTensor<Base> {
    // Exact pinned burn-autodiff ops/tensor.rs Cast, MeanDim, AddScalar, Sqrt and Recip.
    // No fused RMS formula: the restored graph keeps every original primitive edge/store.
    match kind {
        UnaryKind::Cast => Base::float_cast(gradient, input.dtype().into()),
        UnaryKind::AddScalar | UnaryKind::ParameterRoundIn => gradient,
        UnaryKind::MeanRows => {
            let shape = input.shape();
            let reciprocal_width = 1_f64 / shape[1] as f64;
            let ones = Base::float_ones(shape, &gradient.device(), gradient.dtype().into());
            let scaled_ones = Base::float_mul_scalar(ones, reciprocal_width.into());
            let gradient = Base::float_sum_dim(gradient, 1);
            Base::float_mul(scaled_ones, gradient)
        }
        UnaryKind::Sqrt => {
            let value =
                Base::float_div_scalar(Base::float_powf_scalar(input, (-0.5).into()), 2_f32.into());
            Base::float_mul(gradient, value)
        }
        UnaryKind::Recip => {
            let squared_reciprocal = Base::float_powi_scalar(input, (-2).into());
            Base::float_mul(gradient, Base::float_neg(squared_reciprocal))
        }
    }
}

pub(super) fn restore<Base: Backend, Strategy: CheckpointStrategy>(
    input: FloatTensor<Autodiff<Base, Strategy>>,
    output: FloatTensor<Autodiff<Base, Strategy>>,
    kind: UnaryKind,
) -> FloatTensor<Autodiff<Base, Strategy>> {
    match CachedUnary
        .prepare::<Strategy>([input.node()])
        .compute_bound()
        .stateful()
    {
        OpsKind::Tracked(preparation) => {
            preparation.finish((input.into_primitive(), kind), output.into_primitive())
        }
        OpsKind::UnTracked(preparation) => preparation.finish(output.into_primitive()),
    }
}
