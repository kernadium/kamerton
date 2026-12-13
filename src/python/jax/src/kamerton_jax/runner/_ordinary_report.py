"""JAX-owned report and failure projection over the closed protocol representations."""

from kamerton_canonical.runner.protocol.report_records import EngineReport
from kamerton_canonical.runner.protocol.request_records import (
    ParsedRequest,
    RequestArtifactReference,
)
from kamerton_python_shared.runner.artifact_formats import PROTOCOL_CONTRACT
from kamerton_python_shared.runner.report_projection import ordinary_operation_report

from kamerton_jax.configuration import ConfigurationError
from kamerton_jax.engine import (
    EngineStateDumpError,
    EngineStateDumpErrorCode,
    EngineStateLoadError,
    EngineStateLoadErrorCode,
)
from kamerton_jax.engine._configuration import ConfigurationAuthenticationError
from kamerton_jax.kernels import KernelError, KernelErrorCode
from kamerton_jax.optimizer import OptimizerStateError, OptimizerStateErrorCode
from kamerton_jax.tensorpack import TensorPackFormatError

from ._ordinary_admission import resolved_execution
from ._ordinary_errors import OrdinaryRequestError, invalid


def classify_failure(error: Exception) -> OrdinaryRequestError:
    """Keep nonfinite, semantic, byte-format and execution failures distinct."""
    if isinstance(error, OrdinaryRequestError):
        return error
    nonfinite = (
        (isinstance(error, KernelError) and error.code is KernelErrorCode.NONFINITE)
        or (
            isinstance(error, EngineStateDumpError)
            and error.code is EngineStateDumpErrorCode.NONFINITE_VALUE
        )
        or (
            isinstance(error, EngineStateLoadError)
            and error.code is EngineStateLoadErrorCode.NONFINITE_VALUE
        )
        or (
            isinstance(error, OptimizerStateError)
            and error.code is OptimizerStateErrorCode.NONFINITE_VALUE
        )
    )
    if nonfinite:
        return OrdinaryRequestError("non_finite", 3, str(error))
    if isinstance(error, (OSError, TensorPackFormatError)) or (
        isinstance(error, EngineStateLoadError)
        and error.code
        in (
            EngineStateLoadErrorCode.INVALID_ARTIFACT,
            EngineStateLoadErrorCode.TENSORPACK_AUTHENTICATION_FAILED,
            EngineStateLoadErrorCode.PARAMETER_FINGERPRINT_MISMATCH,
        )
    ):
        return OrdinaryRequestError("io_or_format_error", 4, str(error))
    if (
        isinstance(error, OptimizerStateError)
        and error.code is OptimizerStateErrorCode.INVALID_ARTIFACT
    ):
        return OrdinaryRequestError("io_or_format_error", 4, str(error))
    if isinstance(error, (ConfigurationError, ConfigurationAuthenticationError)) or (
        isinstance(error, OptimizerStateError)
        and error.code
        in (
            OptimizerStateErrorCode.INVALID_CONFIGURATION,
            OptimizerStateErrorCode.INVALID_FREEZE_SELECTION,
            OptimizerStateErrorCode.OPTIMIZER_NOT_CONFIGURED,
            OptimizerStateErrorCode.OPTIMIZER_STATE_MISMATCH,
            OptimizerStateErrorCode.UPDATE_COUNT_OVERFLOW,
        )
    ):
        return invalid(str(error))
    return OrdinaryRequestError("failed", 1, str(error) or type(error).__name__)


def ordinary_report(
    request: ParsedRequest,
    outputs: tuple[RequestArtifactReference, ...],
    failure: OrdinaryRequestError | None,
) -> EngineReport:
    """Build no evidence or registration claim beyond the actual implemented source outcome."""
    return ordinary_operation_report(
        request, outputs, failure, PROTOCOL_CONTRACT, resolved_execution
    )
