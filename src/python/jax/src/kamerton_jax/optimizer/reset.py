"""Failure-atomic device-resident python_jax optimizer neuron reset."""

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import final

from kamerton_python_shared.optimizer.reset.custody import ResetTransactionRunner
from kamerton_python_shared.optimizer.state.publication import ResetResultFields
from kamerton_python_shared.optimizer.state.registry_capture import parameter_snapshots_match

from kamerton_jax.configuration import ConfigurationRecord

from .errors import OptimizerStateError, OptimizerStateErrorCode
from .persistence import OptimizerStateAndLedger
from .persistence_dump import _state_tensor_mapping
from .ports import OptimizerParameterSnapshot, OptimizerParameterSource
from .reset_records import AuthenticatedOptimizerReset, OptimizerResetPorts, OptimizerResetRequest
from .reset_transition import execute_reset_transition
from .reset_validation import authenticate_reset
from .state import OptimizerState
from .state_factory import _parameter_source_reader
from .state_identity import state_identity


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class OptimizerResetResult(ResetResultFields[OptimizerParameterSnapshot, OptimizerStateAndLedger]):
    """Publish one complete private parameter/state/ledger/event reset candidate."""


def _validate_reset_post_state(
    authenticated: AuthenticatedOptimizerReset,
    parameters: OptimizerParameterSnapshot,
    construct_state: Callable[[], OptimizerState],
) -> OptimizerState:
    """Keep the native publication validation and its original exception scope."""

    try:
        state = construct_state()
        _state_tensor_mapping(replace(authenticated.context, parameters=parameters), state)
        return state
    except OptimizerStateError:
        raise
    except (AttributeError, MemoryError, TypeError, ValueError) as error:
        raise OptimizerStateError(
            OptimizerStateErrorCode.RESULT_PUBLICATION_FAILED,
            "optimizer reset could not authenticate the complete post-state",
        ) from error


def reset_state(
    configuration: ConfigurationRecord,
    parameter_source: OptimizerParameterSource,
    current: OptimizerStateAndLedger,
    request: OptimizerResetRequest,
    ports: OptimizerResetPorts,
) -> OptimizerResetResult:
    """Build a complete private reset candidate without mutating caller authorities."""

    return ResetTransactionRunner(
        port_type=OptimizerResetPorts,
        snapshot=OptimizerParameterSnapshot,
        state=OptimizerState,
        ledger=OptimizerStateAndLedger,
        result=OptimizerResetResult,
        error_type=OptimizerStateError,
        authenticate=authenticate_reset,
        execute=execute_reset_transition,
        state_identity=state_identity,
        validate_post_state=_validate_reset_post_state,
        source_matches=parameter_snapshots_match,
        source_reader=_parameter_source_reader,
    ).run(configuration, parameter_source, current, request, ports)


__all__ = ["OptimizerResetPorts", "OptimizerResetResult", "reset_state"]
