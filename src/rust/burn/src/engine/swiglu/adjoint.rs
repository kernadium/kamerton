//! One compound SwiGLU production adjoint shared by live and cache-restored outputs.

use super::{
    Autodiff, Backend, Backward, CheckpointStrategy, FloatTensor, Gradients, Ops, OpsKind,
    StoredSwiGluBackend, binary, gate_projection_gradient, up_projection_gradient,
};

#[derive(Clone, Debug)]
struct SwiGluOperands<Base: Backend> {
    up_projection: FloatTensor<Base>,
    gate_projection: FloatTensor<Base>,
}

pub(super) fn bind<Base, Strategy>(
    up_projection: FloatTensor<Autodiff<Base, Strategy>>,
    gate_projection: FloatTensor<Autodiff<Base, Strategy>>,
    cached_output: Option<FloatTensor<Base>>,
) -> FloatTensor<Autodiff<Base, Strategy>>
where
    Base: Backend + StoredSwiGluBackend,
    Strategy: CheckpointStrategy,
{
    #[derive(Debug)]
    struct SwiGluBackward;

    impl<Base> Backward<Base, 2> for SwiGluBackward
    where
        Base: Backend,
    {
        type State = SwiGluOperands<Base>;

        fn backward(
            self,
            operations: Ops<Self::State, 2>,
            gradients: &mut Gradients,
            _checkpointer: &mut burn::backend::autodiff::checkpoint::base::Checkpointer,
        ) {
            let SwiGluOperands {
                up_projection,
                gate_projection,
            } = operations.state;
            let up_gate = gate_projection.clone();
            binary::<Base, _, _>(
                operations.parents,
                operations.node,
                gradients,
                |gradient| up_projection_gradient::<Base>(gradient, up_gate),
                |gradient| {
                    gate_projection_gradient::<Base>(gradient, up_projection, gate_projection)
                },
            );
        }
    }

    match SwiGluBackward
        .prepare::<Strategy>([up_projection.node(), gate_projection.node()])
        .compute_bound()
        .stateful()
    {
        OpsKind::Tracked(preparation) => {
            let state = SwiGluOperands {
                up_projection: up_projection.primitive().clone(),
                gate_projection: gate_projection.primitive().clone(),
            };
            let output = cached_output.unwrap_or_else(|| {
                Base::stored_swiglu(
                    up_projection.into_primitive(),
                    gate_projection.into_primitive(),
                )
            });
            preparation.finish(state, output)
        }
        OpsKind::UnTracked(preparation) => preparation.finish(cached_output.unwrap_or_else(|| {
            Base::stored_swiglu(
                up_projection.into_primitive(),
                gate_projection.into_primitive(),
            )
        })),
    }
}
