"""Current ordinary failure taxonomy shared by native graph and state adapters."""

from kamerton_mojo.engine.device_backend import ModelExecutionFailure
from kamerton_mojo.runner.request.request_parsing import (
    _parse_execution,
    _TokenCursor,
)
from kamerton_mojo.runner.types import (
    EngineRequest,
    RequestedExecution,
    RunnerJsonTokenKind,
)


struct OperationFailure(ImplicitlyCopyable):
    var _exit_code: Int32
    var _unimplemented: Bool
    var _message: String
    var _cache_disposition: UInt8

    def __init__(
        out self,
        _exit_code: Int32,
        _unimplemented: Bool,
        _message: String,
        _cache_disposition: UInt8 = 0,
    ):
        self._exit_code = _exit_code
        self._unimplemented = _unimplemented
        self._message = _message
        self._cache_disposition = _cache_disposition

    def exit_code(self) -> Int32:
        return self._exit_code

    def is_unimplemented(self) -> Bool:
        return self._unimplemented

    def message(self) -> String:
        if self._cache_disposition == 1:
            return (
                self._message
                + " Numerical backward execution did not begin; cache authority is unchanged."
            )
        if self._cache_disposition == 2:
            return (
                self._message
                + " Numerical backward execution began; this invocation's cache authority was consumed. Execute forward again before retrying backward."
            )
        return self._message

    def cache_disposition(self) -> UInt8:
        return self._cache_disposition

    def with_cache_disposition(self, consumed: Bool) -> Self:
        return Self(
            self._exit_code,
            self._unimplemented,
            self._message,
            UInt8(2) if consumed else UInt8(1),
        )


def _usage(message: String) -> OperationFailure:
    return OperationFailure(2, False, message)


def _io(message: String) -> OperationFailure:
    return OperationFailure(4, False, message)


def _unimplemented(message: String) -> OperationFailure:
    return OperationFailure(1, True, message)


def _recipe_requests_fp16(execution: RequestedExecution) -> Bool:
    return (
        execution.master_dtype() == "fp16"
        or execution.compute_dtype() == "fp16"
        or execution.accumulation_dtype() == "fp16"
        or execution.storage_dtype() == "fp16"
    )


def _recipe_requests_fp16(request: EngineRequest) -> Bool:
    if _recipe_requests_fp16(request.requested_execution()):
        return True
    # Inspect only the existing typed execution grammar before configuration
    # validation can collapse its dtype error into a generic request failure.
    # Other malformed configurations retain their ordinary admission path.
    var cursor = _TokenCursor(request.configuration().tokens())
    try:
        cursor.take_kind(RunnerJsonTokenKind.object_start)
        while cursor.current_kind() != RunnerJsonTokenKind.object_end:
            var name = cursor.take_member_name()
            if name == "execution_configuration":
                return _recipe_requests_fp16(_parse_execution(cursor))
            cursor.skip_value()
    except _:
        return False
    return False


def _admit_training_recipe_dtype(
    request: EngineRequest,
) raises OperationFailure:
    # Recognized recipe error, not a claim about hardware capability.
    if _recipe_requests_fp16(request):
        raise _usage("fp16_not_in_training_recipe")


def _model_failure(error: ModelExecutionFailure) -> OperationFailure:
    return OperationFailure(error.exit_code(), False, error.message())
