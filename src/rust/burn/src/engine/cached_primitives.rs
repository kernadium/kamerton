//! Genuine native reverse registrations over authenticated, already-computed outputs.
//!
//! These constructors execute no forward arithmetic. Their adjoints match the pinned
//! burn-autodiff 0.22.0-pre.4 primitive steps, including native accumulation and broadcast order.
//! Only source input and parameter tensors are leaves; every restored intermediate acquires its
//! actual parent edges and backward state through OpsPrep, never a detached substitute leaf.

use burn::backend::autodiff::{Autodiff, checkpoint::strategy::CheckpointStrategy};
use burn::backend::{Backend, Dispatch, Flex, backend_extension, tensor::FloatTensor};
use burn::tensor::{FloatDType, Tensor};
#[cfg(feature = "rocm")]
use burn_cubecl::CubeBackend;

mod binary;
#[cfg(all(test, feature = "cpu"))]
pub(super) mod preparation_observation;
mod unary;

#[derive(Clone, Copy, Debug)]
pub(super) enum UnaryKind {
    Cast,
    ParameterRoundIn,
    MeanRows,
    AddScalar,
    Sqrt,
    Recip,
}

#[derive(Clone, Copy, Debug)]
pub(super) enum BinaryKind {
    Add,
    Multiply,
}

#[cfg_attr(feature = "rocm", backend_extension(Cube, Flex, Autodiff))]
#[cfg_attr(not(feature = "rocm"), backend_extension(Flex, Autodiff))]
trait CachedPrimitiveBackend: Backend {
    fn cached_unary(
        _input: FloatTensor<Self>,
        output: FloatTensor<Self>,
        _kind: UnaryKind,
    ) -> FloatTensor<Self> {
        output
    }

    fn cached_binary(
        _left: FloatTensor<Self>,
        _right: FloatTensor<Self>,
        output: FloatTensor<Self>,
        _kind: BinaryKind,
    ) -> FloatTensor<Self> {
        output
    }
}

#[cfg(feature = "rocm")]
impl CachedPrimitiveBackend for CubeBackend {}

impl CachedPrimitiveBackend for Flex {}

#[cfg(feature = "fusion")]
impl<BackendType: burn_fusion::FusionBackend> CachedPrimitiveBackend
    for burn_fusion::Fusion<BackendType>
{
}

impl<Base: Backend, Strategy: CheckpointStrategy> CachedPrimitiveBackend
    for Autodiff<Base, Strategy>
{
    fn cached_unary(
        input: FloatTensor<Self>,
        output: FloatTensor<Self>,
        kind: UnaryKind,
    ) -> FloatTensor<Self> {
        unary::restore::<Base, Strategy>(input, output, kind)
    }

    fn cached_binary(
        left: FloatTensor<Self>,
        right: FloatTensor<Self>,
        output: FloatTensor<Self>,
        kind: BinaryKind,
    ) -> FloatTensor<Self> {
        binary::restore::<Base, Strategy>(left, right, output, kind)
    }
}

pub(super) fn restore_unary<const RANK: usize>(
    input: Tensor<RANK>,
    output: Tensor<RANK>,
    kind: UnaryKind,
) -> Tensor<RANK> {
    // Tensor::cast returns the original tensor when the dtype is already selected.
    // Preserve that alias (and its accumulation order), rather than inserting a
    // synthetic identity adjoint. The redundant cache slot has already passed
    // the authenticated inventory admission; no forward arithmetic is replayed.
    if matches!(kind, UnaryKind::Cast) && input.dtype() == output.dtype() {
        return input;
    }
    Tensor::from_dispatch(<Dispatch as CachedPrimitiveBackend>::cached_unary(
        input.into_dispatch(),
        output.into_dispatch(),
        kind,
    ))
}

pub(super) fn restore_binary<const RANK: usize>(
    left: Tensor<RANK>,
    right: Tensor<RANK>,
    output: Tensor<RANK>,
    kind: BinaryKind,
) -> Tensor<RANK> {
    Tensor::from_dispatch(<Dispatch as CachedPrimitiveBackend>::cached_binary(
        left.into_dispatch(),
        right.into_dispatch(),
        output.into_dispatch(),
        kind,
    ))
}

#[derive(Clone, Debug)]
pub(super) struct PreparedVector {
    pub(super) stored: Tensor<1>,
    pub(super) wide: Tensor<1>,
}

#[derive(Clone, Debug)]
pub(super) struct PreparedMatrix {
    pub(super) stored: Tensor<2>,
    pub(super) projection_operand: Tensor<2>,
}

/// Rounds the compute operand, not the FP32 master-gradient edge.
pub(super) fn parameter_round_in(master: Tensor<1>, storage: FloatDType) -> PreparedVector {
    #[cfg(all(test, feature = "cpu"))]
    preparation_observation::vector();
    let stored = master.clone().without_autodiff().cast(storage);
    let wide = stored.clone().cast(FloatDType::F32);
    let wide = restore_unary(master, wide, UnaryKind::ParameterRoundIn);
    PreparedVector { stored, wide }
}

/// Prepares the selected matrix operand and transpose without changing its autodiff authority.
pub(super) fn matrix_round_in(master: Tensor<2>, storage: FloatDType) -> PreparedMatrix {
    #[cfg(all(test, feature = "cpu"))]
    preparation_observation::matrix();
    let stored = master.cast(storage);
    let transposed = stored.clone().transpose();
    PreparedMatrix {
        stored,
        projection_operand: transposed,
    }
}
