//! Pinned native Add/Mul adjoints over exact cached operands, without forward arithmetic.

use burn::backend::autodiff::{
    Autodiff,
    checkpoint::{base::Checkpointer, strategy::CheckpointStrategy},
    grads::Gradients,
    ops::{Backward, Ops, OpsKind, binary, broadcast_shape},
};
use burn::backend::{Backend, TensorMetadata, tensor::FloatTensor};

use super::BinaryKind;

#[derive(Debug)]
struct CachedBinary;

impl<Base: Backend> Backward<Base, 2> for CachedBinary {
    type State = (FloatTensor<Base>, FloatTensor<Base>, BinaryKind);

    fn backward(
        self,
        operations: Ops<Self::State, 2>,
        gradients: &mut Gradients,
        _checkpointer: &mut Checkpointer,
    ) {
        let (left, right, kind) = operations.state;
        let left_shape = left.shape();
        let right_shape = right.shape();
        // Native binary() preserves left/right accumulation order, including square's two
        // references to the same parent; replacing it with a fused 2*input adjoint is forbidden.
        binary::<Base, _, _>(
            operations.parents,
            operations.node,
            gradients,
            |gradient| {
                let gradient = match kind {
                    BinaryKind::Add => gradient,
                    BinaryKind::Multiply => Base::float_mul(gradient, right),
                };
                broadcast_shape::<Base>(gradient, &left_shape)
            },
            |gradient| {
                let gradient = match kind {
                    BinaryKind::Add => gradient,
                    BinaryKind::Multiply => Base::float_mul(gradient, left),
                };
                broadcast_shape::<Base>(gradient, &right_shape)
            },
        );
    }
}

pub(super) fn restore<Base: Backend, Strategy: CheckpointStrategy>(
    left: FloatTensor<Autodiff<Base, Strategy>>,
    right: FloatTensor<Autodiff<Base, Strategy>>,
    output: FloatTensor<Autodiff<Base, Strategy>>,
    kind: BinaryKind,
) -> FloatTensor<Autodiff<Base, Strategy>> {
    match CachedBinary
        .prepare::<Strategy>([left.node(), right.node()])
        .compute_bound()
        .stateful()
    {
        OpsKind::Tracked(preparation) => preparation.finish(
            (left.into_primitive(), right.into_primitive(), kind),
            output.into_primitive(),
        ),
        OpsKind::UnTracked(preparation) => preparation.finish(output.into_primitive()),
    }
}
