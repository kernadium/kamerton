//! CubeCl host-refusal binding for the single backend-free direct tensor traversal.

#[cfg(test)]
#[path = "tensor_conversion/when_tensor_conversion_is_exercised_tests.rs"]
mod when_tensor_conversion_is_exercised_tests;

use crate::{CubeClGraphError, CubeClGraphStage, CubeClGraphTensorRole};
use half::bf16;
use kamerton_device_support::tensor_conversion::{
    TargetTensorConversionErrorMap, TensorConversionTarget,
};

/// Engine-owned target descriptor binding direct tensor-conversion refusals to CubeCL graph errors.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CubeClTensorConversionTarget;

impl TensorConversionTarget for CubeClTensorConversionTarget {
    type Role = CubeClGraphTensorRole;
    type Stage = CubeClGraphStage;
    const SOURCE_ROLE: Self::Role = CubeClGraphTensorRole::DTypeConversionSource;
    const RESULT_STAGE: Self::Stage = CubeClGraphStage::DTypeConversionResult;

    fn non_finite_materialized(stage: Self::Stage, index: usize) -> CubeClGraphError {
        CubeClGraphError::NonFiniteMaterialized { stage, index }
    }
}

/// Engine-owned binding of tensor-conversion refusals to existing CubeCl roles and stages.
pub(crate) type TensorConversionErrorMap =
    TargetTensorConversionErrorMap<CubeClTensorConversionTarget>;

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
/// Returns the existing CubeCl role/stage refusal for the first invalid logical element.
pub fn convert_tensor(
    request: TensorConversionHostRequest<'_>,
) -> Result<TensorConversionResult, CubeClGraphError> {
    kamerton_dtypes::convert_tensor(request, bf16::from_bits)
}
