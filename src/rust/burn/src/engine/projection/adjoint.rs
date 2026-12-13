//! One production projection adjoint shared by live forward and cached-output restoration.

use super::{
    Autodiff, Backend, Backward, CheckpointStrategy, DType, FloatTensor, Gradients, Ops, OpsKind,
    OutputTypedMatmulBackend, ProjectionContext, TensorMetadata, binary,
};

#[derive(Clone, Debug)]
struct ProjectionOperands<Base: Backend> {
    normalized: FloatTensor<Base>,
    transposed_weight: FloatTensor<Base>,
    failures: ProjectionContext,
}

pub(super) fn bind<Base, Strategy>(
    normalized: FloatTensor<Autodiff<Base, Strategy>>,
    transposed_weight: FloatTensor<Autodiff<Base, Strategy>>,
    failures: ProjectionContext,
    output_dtype: DType,
    cached_output: Option<FloatTensor<Base>>,
) -> FloatTensor<Autodiff<Base, Strategy>>
where
    Base: Backend + OutputTypedMatmulBackend,
    Strategy: CheckpointStrategy,
{
    match ProjectionBackward
        .prepare::<Strategy>([normalized.node(), transposed_weight.node()])
        .compute_bound()
        .stateful()
    {
        OpsKind::Tracked(preparation) => {
            let state = ProjectionOperands {
                normalized: normalized.primitive().clone(),
                transposed_weight: transposed_weight.primitive().clone(),
                failures: failures.clone(),
            };
            let output = cached_output.unwrap_or_else(|| {
                Base::output_typed_matmul(
                    normalized.into_primitive(),
                    transposed_weight.into_primitive(),
                    output_dtype,
                    failures,
                )
            });
            preparation.finish(state, output)
        }
        OpsKind::UnTracked(preparation) => preparation.finish(cached_output.unwrap_or_else(|| {
            Base::output_typed_matmul(
                normalized.into_primitive(),
                transposed_weight.into_primitive(),
                output_dtype,
                failures,
            )
        })),
    }
}

#[derive(Debug)]
struct ProjectionBackward;

impl<Base> Backward<Base, 2> for ProjectionBackward
where
    Base: Backend + OutputTypedMatmulBackend,
{
    type State = ProjectionOperands<Base>;

    fn backward(
        self,
        operations: Ops<Self::State, 2>,
        gradients: &mut Gradients,
        _checkpointer: &mut burn::backend::autodiff::checkpoint::base::Checkpointer,
    ) {
        let ProjectionOperands {
            normalized,
            transposed_weight,
            failures,
        } = operations.state;
        let input_dtype = normalized.dtype();
        let input_failures = failures.clone();
        binary::<Base, _, _>(
            operations.parents,
            operations.node,
            gradients,
            move |gradient| {
                let gradient = Base::float_cast(gradient, input_dtype.into());
                Base::output_typed_matmul(
                    gradient,
                    Base::float_transpose(transposed_weight),
                    input_dtype,
                    input_failures,
                )
            },
            move |gradient| {
                let gradient = Base::float_cast(gradient, input_dtype.into());
                Base::output_typed_matmul(
                    Base::float_transpose(normalized),
                    gradient,
                    DType::F32,
                    failures,
                )
            },
        );
    }
}
