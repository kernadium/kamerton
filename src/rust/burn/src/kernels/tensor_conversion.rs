//! Burn host-refusal binding for the single backend-free direct tensor traversal.

#[cfg(test)]
#[path = "tensor_conversion/tests.rs"]
mod when_tensor_conversion_is_exercised_tests;

use crate::{BurnGraphError, BurnGraphStage, BurnGraphTensorRole};
use burn::tensor::bf16;
use kamerton_device_support::tensor_conversion::{
    TargetTensorConversionErrorMap, TensorConversionTarget,
};

/// Engine-owned target descriptor binding direct tensor-conversion refusals to Burn graph errors.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BurnTensorConversionTarget;

impl TensorConversionTarget for BurnTensorConversionTarget {
    type Role = BurnGraphTensorRole;
    type Stage = BurnGraphStage;
    const SOURCE_ROLE: Self::Role = BurnGraphTensorRole::DTypeConversionSource;
    const RESULT_STAGE: Self::Stage = BurnGraphStage::DTypeConversionResult;

    fn non_finite_materialized(stage: Self::Stage, index: usize) -> BurnGraphError {
        BurnGraphError::NonFiniteMaterialized { stage, index }
    }
}

/// Engine-owned binding of tensor-conversion refusals to existing Burn roles and stages.
pub(crate) type TensorConversionErrorMap =
    TargetTensorConversionErrorMap<BurnTensorConversionTarget>;

/// Borrowed canonical binary64 request admitted with this engine's existing host refusals.
pub type TensorConversionHostRequest<'storage> =
    kamerton_dtypes::TensorConversionHostRequest<'storage, TensorConversionErrorMap>;
/// Fresh exact values using this engine's bfloat16 storage type.
pub type TensorConversionValues = kamerton_dtypes::TensorConversionValues<bf16>;
/// Owned shape, exact fresh values and executed-route disclosure.
pub type TensorConversionResult = kamerton_dtypes::TensorConversionResult<bf16>;

/// Converts canonical host values through the shared exact direct-RNE scalar traversal.
///
/// This remains distinct from the engine's compute-storage kernel probes.
///
/// # Errors
/// Returns the existing Burn role/stage refusal for the first invalid logical element.
pub fn convert_tensor(
    request: TensorConversionHostRequest<'_>,
) -> Result<TensorConversionResult, BurnGraphError> {
    kamerton_dtypes::convert_tensor(request, bf16::from_bits)
}
