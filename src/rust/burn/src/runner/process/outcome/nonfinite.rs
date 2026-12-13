//! Typed cause facts only; no display-string taxonomy or shared numerical law.

use crate::optimizer::{OptimizerResetMaterialProviderError, OptimizerStateLoadError};
use crate::{
    BurnEngineStateError, BurnGraphBackwardError, BurnGraphError,
    BurnOptimizerComparisonExportError, BurnParameterInitializationError, OptimizerStepError,
};

use std::error::Error;

pub(in crate::process) fn has_nonfinite_cause(error: &(dyn Error + 'static)) -> bool {
    let mut current = error;
    loop {
        if optimizer_cause(current) || material_cause(current) || graph_cause(current) {
            return true;
        }
        let Some(source) = current.source() else {
            return false;
        };
        current = source;
    }
}

fn optimizer_cause(current: &(dyn Error + 'static)) -> bool {
    matches!(
        current.downcast_ref::<crate::engine::ActivationCacheError>(),
        Some(crate::engine::ActivationCacheError::NonFinite)
    ) || matches!(
        current.downcast_ref::<OptimizerResetMaterialProviderError>(),
        Some(OptimizerResetMaterialProviderError::NonFiniteValue)
    ) || matches!(
        current.downcast_ref::<OptimizerStepError>(),
        Some(OptimizerStepError::NonFiniteStepValue | OptimizerStepError::NonFiniteStepReceipt(_))
    )
}

fn material_cause(current: &(dyn Error + 'static)) -> bool {
    matches!(
        current.downcast_ref::<crate::runner::diagnostic_snapshot::BurnDiagnosticCaptureError>(),
        Some(
            crate::runner::diagnostic_snapshot::BurnDiagnosticCaptureError::NonFiniteDeviceTensor { .. }
        )
    ) || matches!(
        current.downcast_ref::<kamerton_dtypes::BlockwiseQ8CodecError>(),
        Some(kamerton_dtypes::BlockwiseQ8CodecError::NonFiniteValue)
    ) || matches!(
        current.downcast_ref::<BurnOptimizerComparisonExportError>(),
        Some(BurnOptimizerComparisonExportError::NonFiniteDeviceTensor { .. })
    ) || matches!(
        current.downcast_ref::<OptimizerStateLoadError>(),
        Some(OptimizerStateLoadError::NonFiniteStateValue)
    ) || matches!(
        current.downcast_ref::<BurnParameterInitializationError>(),
        Some(BurnParameterInitializationError::NonFiniteValue)
    )
}

fn graph_cause(current: &(dyn Error + 'static)) -> bool {
    matches!(
        current.downcast_ref::<BurnEngineStateError>(),
        Some(BurnEngineStateError::NonFiniteMaterialized { .. })
    ) || matches!(
        current.downcast_ref::<BurnGraphBackwardError>(),
        Some(BurnGraphBackwardError::NonFiniteBoundaryValue { .. })
    ) || matches!(
        current.downcast_ref::<BurnGraphError>(),
        Some(
            BurnGraphError::NonFiniteHostInput { .. }
                | BurnGraphError::NonFiniteMaterialized { .. }
                | BurnGraphError::NonFiniteGradient { .. }
        )
    )
}
