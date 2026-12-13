"""JAX adapter for statically named optimizer-owned update programs."""

from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
from kamerton_python_shared.optimizer.program.input_signatures import (
    OptimizerProgramInputReader,
    authenticate_program_input_signature,
    require_cohort_activity,
    require_optimizer_parameter_extents,
)
from kamerton_python_shared.optimizer.state.registry_capture import (
    GradientBindingReaders,
    GradientSnapshotSource,
    gradient_registry_snapshot_failure,
)

from kamerton_jax._internal.compilation import compile_program
from kamerton_jax.configuration import ParameterShapePlan, TensorShape
from kamerton_jax.data_type import (
    ElementDataType,
    TensorView,
    TensorViewError,
)
from kamerton_jax.engine import GradientRegistry
from kamerton_jax.engine.parameters.gradient_registry import GradientRegistryAuthenticationError
from kamerton_jax.optimizer.errors import (
    OptimizerDeviceOperationError,
    OptimizerParameterSourceError,
)
from kamerton_jax.optimizer.ports import (
    OptimizerGradientSnapshot,
    OptimizerParameterBinding,
)
from kamerton_jax.optimizer.program_ports import (
    AdamW32ParameterRequest,
    AdvanceCohortProductsRequest,
    ExecutedOptimizerProgramReceipt,
    HybridBlockwiseParameterRequest,
    OptimizerProgramRequest,
    _complete_optimizer_program,
)

from . import jax_backend
from .optimizer_device_adapter import (
    _authenticate_program_inputs,
    _authenticate_program_outputs,
    compile_optimizer_program,
)

type _CompiledOptimizerProgram = Callable[..., tuple[jax.Array, ...]]

_Q8_BLOCK_SIZE = 256  # contract: OPT-STATE-001 256-value q8 block; not a hardware value.
_MAXIMUM_SIGNED_32 = (1 << 31) - 1  # Native parameter offsets use jnp.arange(dtype=int32).
_STATIC_ARGUMENTS = ("cohort_address", "apply_weight_decay")


@lru_cache(maxsize=1)
def _compiled_programs() -> dict[type[object], _CompiledOptimizerProgram]:
    # Static import: ARCH-001 permits this adapter-to-optim-program edge only.
    from kamerton_jax.optimizer.device_program import programs

    return {
        AdvanceCohortProductsRequest: compile_optimizer_program(
            programs.advance_all_cohort_products
        ),
        AdamW32ParameterRequest: compile_optimizer_program(
            programs.adamw32_parameter, *_STATIC_ARGUMENTS
        ),
        HybridBlockwiseParameterRequest: compile_optimizer_program(
            programs.hybrid_blockwise_parameter, *_STATIC_ARGUMENTS
        ),
    }


@lru_cache(maxsize=1)
def _compiled_ieee_route_hybrid_program() -> _CompiledOptimizerProgram:
    """The q8 program without the float64 steps, for a route that keeps IEEE subnormals."""
    # Static import: ARCH-001 permits this adapter-to-optim-program edge only.
    from kamerton_jax.optimizer.device_program import programs

    return compile_optimizer_program(
        programs.hybrid_blockwise_parameter_on_ieee_route, *_STATIC_ARGUMENTS
    )


class GradientRegistrySource(
    GradientSnapshotSource[GradientRegistry, ParameterShapePlan, OptimizerGradientSnapshot]
):
    """Adapt the native registry with its own backend validator and refusal boundary."""

    __slots__ = ()
    _plan_type = ParameterShapePlan
    _source_error = OptimizerParameterSourceError
    _snapshot_failure = gradient_registry_snapshot_failure(
        GradientRegistryAuthenticationError, OptimizerParameterSourceError
    )
    _binding_readers = GradientBindingReaders(
        jax_backend.reauthenticate_view,
        OptimizerParameterBinding,
        GradientRegistryAuthenticationError,
    )
    _snapshot_constructor = OptimizerGradientSnapshot


_program_input_reader = OptimizerProgramInputReader[TensorView, TensorShape, ElementDataType](
    (AdvanceCohortProductsRequest, AdamW32ParameterRequest),
    TensorShape,
    (ElementDataType.FP32, ElementDataType.UINT8),
)


def _authenticate_inputs(request: OptimizerProgramRequest) -> TensorView:
    return authenticate_program_input_signature(
        lambda: _program_input_reader.read(request),
        _authenticate_program_inputs,
        lambda: require_cohort_activity(
            request.cohort_activity,
            (0, request.first_beta_product.descriptor.storage_extent_elements),
            refusal=OptimizerDeviceOperationError,
            message="optimizer cohort activity differs from its authenticated signature",
        ),
        lambda: _authenticate_parameter_extents(request),
    )


def _authenticate_parameter_extents(
    request: OptimizerProgramRequest,
) -> None:
    require_optimizer_parameter_extents(
        request,
        (_MAXIMUM_SIGNED_32, _Q8_BLOCK_SIZE),
        OptimizerDeviceOperationError,
    )


@dataclass(slots=True)
class _TransactionUploadCache:
    """Uploads reused only within one transaction when device and exact bytes match."""

    scalars: dict[tuple[object, bytes], jax.Array]
    activities: dict[tuple[object, bytes], jax.Array]

    def scalar(self, device: object, value: float) -> jax.Array:
        raw = np.asarray(value, dtype=np.float32)
        key = (device, raw.tobytes())
        cached = self.scalars.get(key)
        if cached is None:
            cached = cast(jax.Array, jax.device_put(raw, device=device, may_alias=False))
            self.scalars[key] = cached
        return cached

    def activity(self, device: object, effective_bits: bytes) -> jax.Array:
        key = (device, effective_bits)
        cached = self.activities.get(key)
        if cached is None:
            cached = cast(
                jax.Array,
                jax.device_put(
                    np.frombuffer(effective_bits, dtype=np.uint8),
                    device=device,
                    may_alias=False,
                ),
            )
            self.activities[key] = cached
        return cached


_ACTIVE_TRANSACTION_UPLOADS: ContextVar[_TransactionUploadCache | None] = ContextVar(
    "_ACTIVE_TRANSACTION_UPLOADS", default=None
)


def _device_scalar(anchor: TensorView, value: float) -> jax.Array:
    array = jax_backend.logical_array(anchor)
    device = next(iter(array.devices()))
    uploads = _ACTIVE_TRANSACTION_UPLOADS.get()
    if uploads is not None:
        return uploads.scalar(device, value)
    return cast(
        jax.Array,
        jax.device_put(np.asarray(value, dtype=np.float32), device=device, may_alias=False),
    )


def _scalar_arrays(
    request: AdamW32ParameterRequest | HybridBlockwiseParameterRequest,
) -> tuple[jax.Array, ...]:
    values = request.scalars
    return tuple(
        _device_scalar(request.parameter, value)
        for value in (
            values.learning_rate,
            values.beta_one,
            values.beta_two,
            values.optimizer_epsilon,
            values.weight_decay,
        )
    )


def _cohort_address(
    request: AdamW32ParameterRequest | HybridBlockwiseParameterRequest,
) -> tuple[int, int, int, bool]:
    scalars = request.scalars
    return (
        scalars.cohort_base,
        scalars.cohort_divisor,
        scalars.cohort_modulus,
        scalars.cohort_by_modulus,
    )


def _flushes_subnormal_floats(platform: str) -> bool:
    # Static import: ARCH-001 permits this adapter-to-optim-program edge only.
    from kamerton_jax.optimizer.device_program.programs import flushes_subnormal_floats

    return flushes_subnormal_floats(platform)


def _execute_request(request: OptimizerProgramRequest) -> tuple[jax.Array, ...]:
    execute = _compiled_programs()[type(request)]
    arrays = tuple(jax_backend.logical_array(view) for view in request.input_views)
    product_count = request.first_beta_product.descriptor.storage_extent_elements
    activity = request.cohort_activity.bits or b"\x01" * product_count
    device = next(iter(arrays[0].devices()))
    uploads = _ACTIVE_TRANSACTION_UPLOADS.get()
    device_activity = (
        uploads.activity(device, activity)
        if uploads is not None
        else jax.device_put(np.frombuffer(activity, dtype=np.uint8), device=device, may_alias=False)
    )
    if type(request) is AdvanceCohortProductsRequest:
        scalars = (
            _device_scalar(request.first_beta_product, request.beta_one),
            _device_scalar(request.first_beta_product, request.beta_two),
        )
        return execute(*arrays, *scalars, device_activity)
    moment_operand_count = 6 if type(request) is HybridBlockwiseParameterRequest else 4
    arguments = (
        arrays[:moment_operand_count],
        (*arrays[moment_operand_count:], device_activity),
        _scalar_arrays(request),
    )
    static_arguments = {
        "cohort_address": _cohort_address(request),
        "apply_weight_decay": request.scalars.apply_weight_decay,
    }
    if type(request) is HybridBlockwiseParameterRequest:
        if not _flushes_subnormal_floats(device.platform):
            execute = _compiled_ieee_route_hybrid_program()
        # Persisted q8 nearest-code distance is binary64; keep ambient x64 unchanged.
        with jax.enable_x64():
            return execute(*arguments, **static_arguments)
    return execute(*arguments, **static_arguments)


def _authenticate_outputs(
    request: OptimizerProgramRequest,
    anchor: TensorView,
    arrays: tuple[jax.Array, ...],
) -> tuple[TensorView, ...]:
    return _authenticate_program_outputs(
        request.input_views, request.output_specs, anchor, arrays, "program"
    )


class JaxOptimizerStepDeviceOperations:
    """Invoke, synchronize, and authenticate the closed python_jax update program set."""

    def execute_optimizer_transaction(
        self,
        products: AdvanceCohortProductsRequest,
        parameter_templates: tuple[AdamW32ParameterRequest | HybridBlockwiseParameterRequest, ...],
    ) -> tuple[ExecutedOptimizerProgramReceipt, ...]:
        """Keep statuses on device and seal the entire apply after one scalar read."""
        if (
            type(products) is not AdvanceCohortProductsRequest
            or type(parameter_templates) is not tuple
            or not parameter_templates
            or any(
                type(request) not in (AdamW32ParameterRequest, HybridBlockwiseParameterRequest)
                for request in parameter_templates
            )
        ):
            raise OptimizerDeviceOperationError("optimizer transaction requests must be exact")
        token = _ACTIVE_TRANSACTION_UPLOADS.set(_TransactionUploadCache({}, {}))
        try:
            pending = [_execute_pending_program(products)]
            product_views = pending[0][1]
            for template in parameter_templates:
                request = replace(
                    template,
                    first_beta_product=product_views[0],
                    second_beta_product=product_views[1],
                )
                pending.append(_execute_pending_program(request))
            collective_status = _aggregate_invalid_statuses(tuple(item[3] for item in pending))
            if bool(jax.device_get(collective_status)):
                raise OptimizerDeviceOperationError(
                    "optimizer transaction refused nonfinite or invalid resident state"
                )
            return tuple(
                _complete_optimizer_program(request, views, outputs)
                for request, views, outputs, _status in pending
            )
        except OptimizerDeviceOperationError:
            raise
        except (
            KeyError,
            MemoryError,
            RuntimeError,
            TensorViewError,
            TypeError,
            ValueError,
        ) as error:
            raise OptimizerDeviceOperationError(
                "optimizer transaction completion failed"
            ) from error
        finally:
            _ACTIVE_TRANSACTION_UPLOADS.reset(token)


__all__ = ["GradientRegistrySource", "JaxOptimizerStepDeviceOperations"]


@compile_program
def _aggregate_invalid_statuses(statuses: tuple[jax.Array, ...]) -> jax.Array:
    """One device Boolean OR; no per-parameter host conversion or branch."""
    # Every output of one XLA execution shares its completion event, so waiting on
    # this final aggregated status implies all updated state outputs are ready too;
    # keep the host wait on this final status rather than an earlier status.
    return jnp.any(jnp.stack(statuses))


def _execute_pending_program(
    request: OptimizerProgramRequest,
) -> tuple[OptimizerProgramRequest, tuple[TensorView, ...], tuple[jax.Array, ...], jax.Array]:
    anchor = _authenticate_inputs(request)
    result = _execute_request(request)
    outputs, status = result[:-1], result[-1]
    views = _authenticate_outputs(request, anchor, outputs)
    return request, views, outputs, status
