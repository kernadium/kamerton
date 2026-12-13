"""Live, engine-owned capability target observation for python_iree."""

from __future__ import annotations

from typing import Never

from ...kernels.errors import TargetIdentityNotObservedError
from ...kernels.execution_target import LOCAL_TASK_TARGET, selected_execution_target
from ...kernels.host_cpu_target import resolved_host_cpu_target
from ...kernels.runtime_owner import (
    KernelError,
    _IreeRuntimeIdentity,
    _query_runtime_identity,
    _query_runtime_selection,
)
from ..errors import EngineError, EngineErrorCode
from .capability_observation import (
    RuntimeCapabilityObservation,
    require_observation_producer,
    runtime_selection_capability_observation,
)


class CapabilityTargetNotObservedError(EngineError):
    """The selected route's own HAL query did not observe its one target device.

    It keeps the engine code and message every other caller already handles; the capabilities
    verb answers it with the route's target_identity_observed predicate refusal.
    """


def _refuse(code: EngineErrorCode, message: str) -> Never:
    raise EngineError(code, message)


def _live_identity() -> _IreeRuntimeIdentity:
    target = selected_execution_target()
    word = target.device_word
    try:
        identity = _query_runtime_identity()
    except TargetIdentityNotObservedError as error:
        raise CapabilityTargetNotObservedError(
            EngineErrorCode.RUNTIME_FAILURE,
            f"IREE/{word} capability query failed: {error}",
        ) from error
    except KernelError as error:
        raise EngineError(
            EngineErrorCode.RUNTIME_FAILURE,
            f"IREE/{word} capability query failed: {error}",
        ) from error
    except Exception as error:
        raise EngineError(
            EngineErrorCode.RUNTIME_FAILURE,
            f"IREE/{word} capability query failed: {type(error).__name__}: {error}",
        ) from error
    if type(identity) is not _IreeRuntimeIdentity:
        _refuse(
            EngineErrorCode.RUNTIME_FAILURE,
            f"IREE/{word} capability query returned an unauthenticated runtime identity",
        )
    if (
        identity.compiler_target_device != target.compiler_target_device
        or identity.hal_driver != target.hal_driver
        or identity.target_architecture != target.target_architecture
    ):
        raise CapabilityTargetNotObservedError(
            EngineErrorCode.UNSUPPORTED_EXECUTION_PROFILE,
            f"the live IREE context does not match the IREE {word}/{target.target_architecture} "
            "source route",
        )
    if identity.hal_devices_enumerated != 1 or not identity.hal_device_id:
        raise CapabilityTargetNotObservedError(
            EngineErrorCode.RUNTIME_FAILURE,
            f"the live IREE context does not retain exactly one identified {word} device",
        )
    return identity


def observe_runtime_capability_target(
    producer_identity_sha256: str,
) -> RuntimeCapabilityObservation:
    """Observe the actual singleton HAL record; opens a device and requires a reserved slot."""
    producer = require_observation_producer(producer_identity_sha256)
    identity = _live_identity()
    selection = _query_runtime_selection()
    if selection.identity is not identity:
        _refuse(
            EngineErrorCode.RUNTIME_FAILURE,
            "retained capability query is not bound to the same live HAL identity",
        )
    host = resolved_host_cpu_target() if selected_execution_target() is LOCAL_TASK_TARGET else None
    return runtime_selection_capability_observation(selection, producer, host)
