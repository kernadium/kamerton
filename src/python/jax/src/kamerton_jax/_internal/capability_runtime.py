"""Physical JAX capability observations/probes; never infer a registered predicate."""

from pathlib import Path
from tempfile import TemporaryDirectory

import jax
import jax.numpy as jnp
import numpy as np
from jax.stages import Lowered
from kamerton_python_shared.capability.compiler_emission import (
    EmittedCapabilityFile,
    capture_emitted_files,
)

from kamerton_jax.data_type import ElementDataType, TensorView
from kamerton_jax.engine.capability.capability_assessment import (
    CapabilityStorageWitnessMismatchError,
    ExecutedDTypeObservation,
)
from kamerton_jax.engine.capability.capability_observation import (
    JAX_COMPUTE_CAPABILITY_SCHEME,
    JAX_CPU_DEVICE_TUPLE_SCHEME,
    CapabilityRuntimeDevice,
    CapabilityTargetNotObservedError,
    jax_cpu_device_tuple,
)
from kamerton_jax.engine.capability.capability_topology import (
    TOPOLOGY_RUNTIME_PROPERTIES,
    TopologyPropertyObservation,
)

from . import jax_backend
from .execution_device import ROCM_DEVICE

# Exact SDK type at the adapter boundary; runner does not import vendor APIs.
JaxProofRuntimeError = jax.errors.JaxRuntimeError


def _execute_retained_compilation(
    lowered: Lowered, operands: tuple[jax.Array, ...]
) -> tuple[jax.Array, str, tuple[EmittedCapabilityFile, ...], tuple[tuple[str, str], ...]]:
    """Retain actual per-compile outputs without changing global/compiler math policy.

    The pinned source_mapper uses this same xla_dump_to compilation option.
    Only this invocation's new private directory is removed at teardown; all
    emitted bytes are retained in the returned record. HLO is not ISA proof.
    """
    with TemporaryDirectory(prefix="jax-capability-compile-") as directory:
        options = (("xla_dump_to", directory),)
        compiled = lowered.compile(dict(options))
        result = compiled(*operands)
        if not isinstance(result, jax.Array):
            raise RuntimeError("capability probe returned foreign native storage")
        result.block_until_ready()
        compiler_text = compiled.as_text()
        if type(compiler_text) is not str or not compiler_text:
            raise RuntimeError("dtype probe did not expose native compiler text")
        files = capture_emitted_files(Path(directory), len(compiler_text.encode("utf-8")))
        return result, compiler_text, files, options


def _selected_storage_name() -> str:
    """The selected route's storage word for refusals: "ROCm" on the GPU route, "CPU" on CPU."""
    return jax_backend.selected_execution_device().storage_name


def _selected_device(anchor: TensorView) -> jax.Device:
    """Read the sole device from already reauthenticated native storage."""
    devices = jax_backend.logical_array(anchor).devices()
    if len(devices) != 1:
        raise CapabilityTargetNotObservedError("capability anchor does not own one selected device")
    return next(iter(devices))


def observe_runtime_device(anchor: TensorView) -> CapabilityRuntimeDevice:
    """Read the selected route's target identity from the exact JAX Device owning the anchor."""
    if jax_backend.selected_execution_device() is ROCM_DEVICE:
        return _observe_compute_capability(anchor)
    return _observe_cpu_device_tuple(anchor)


def _observe_compute_capability(anchor: TensorView) -> CapabilityRuntimeDevice:
    """Read compute_capability from the exact JAX Device owning the ROCm anchor storage."""
    jax_backend.reauthenticate_view(anchor)
    if not jax_backend.is_rocm_device(anchor):
        raise CapabilityTargetNotObservedError(
            "target observation requires executable ROCm storage"
        )
    device = _selected_device(anchor)
    capability: object = getattr(device, "compute_capability", None)
    kind: object = getattr(device, "device_kind", None)
    ordinal: object = getattr(device, "id", None)
    if (
        type(capability) is not str
        or not capability
        or type(kind) is not str
        or type(ordinal) is not int
    ):
        raise CapabilityTargetNotObservedError(
            "JAX did not expose its exact compute_capability token"
        )
    _storage_kind, storage_ordinal = jax_backend.device_identity(anchor)
    return CapabilityRuntimeDevice(
        capability, ordinal, storage_ordinal, kind, JAX_COMPUTE_CAPABILITY_SCHEME
    )


def _observe_cpu_device_tuple(anchor: TensorView) -> CapabilityRuntimeDevice:
    """Read jax_cpu_device_tuple from the exact JAX Device owning the CPU anchor storage.

    PROTOCOL-001 rules[10]: platform, device_kind and id come from that one Device, never
    from a second device query, client attributes, compiler flags or host CPU labels. This
    adapter reads and frames them; the engine admits the join (platform cpu, device zero).
    """
    jax_backend.reauthenticate_view(anchor)
    if not jax_backend.is_route_device(anchor):
        raise CapabilityTargetNotObservedError("target observation requires executable CPU storage")
    device = _selected_device(anchor)
    platform: object = getattr(device, "platform", None)
    kind: object = getattr(device, "device_kind", None)
    ordinal: object = getattr(device, "id", None)
    if type(platform) is not str or type(kind) is not str or type(ordinal) is not int:
        raise CapabilityTargetNotObservedError("JAX did not expose its exact CPU device tuple")
    if ordinal < 0:
        raise CapabilityTargetNotObservedError("JAX CPU device id is negative")
    _storage_kind, storage_ordinal = jax_backend.device_identity(anchor)
    return CapabilityRuntimeDevice(
        jax_cpu_device_tuple(platform, kind, ordinal),
        ordinal,
        storage_ordinal,
        kind,
        JAX_CPU_DEVICE_TUPLE_SCHEME,
    )


def observe_topology_properties(anchor: TensorView) -> tuple[TopologyPropertyObservation, ...]:
    """Execute each direct query on the authenticated selected JAX Device only.

    No architecture table, Torch/HIP device substitution, DRAM memory_stats or
    compiler flag supplies a missing fact. Operational getter failures propagate.
    """
    identity = observe_runtime_device(anchor)
    device = _selected_device(anchor)
    rows: list[TopologyPropertyObservation] = []
    for fact_id, property_name in TOPOLOGY_RUNTIME_PROPERTIES:
        try:
            value: object = getattr(device, property_name)
        except AttributeError as error:
            if property_name in dir(device):
                raise RuntimeError("an exposed JAX topology getter failed") from error
            rows.append(TopologyPropertyObservation(fact_id, property_name, False, None))
        else:
            if type(value) is not int:
                raise ValueError("exposed JAX topology property must be an exact integer")
            rows.append(TopologyPropertyObservation(fact_id, property_name, True, value))
    jax_backend.reauthenticate_view(anchor)
    if observe_runtime_device(anchor) != identity:
        raise CapabilityTargetNotObservedError("selected device changed during topology queries")
    return tuple(rows)


class JaxCapabilityObservationOperations:
    """Serve only direct property reads and reauthentication, never capability policy."""

    __slots__ = ()

    def reauthenticate_view(self, anchor: TensorView) -> None:
        jax_backend.reauthenticate_view(anchor)

    def is_executable_route_device(self, anchor: TensorView) -> bool:
        return jax_backend.is_route_device(anchor)

    def observe_runtime_device(self, anchor: TensorView) -> CapabilityRuntimeDevice:
        return observe_runtime_device(anchor)

    def execute_dtype_probe(
        self, anchor: TensorView, dtype: ElementDataType
    ) -> ExecutedDTypeObservation:
        """Execute/read a tiny native dtype operation on the anchor's actual device.

        Integer-valued additions have exact representable results in all three
        dtypes. Their success is dtype execution evidence, not a strict battery,
        denorm characterization or proof of matrix/library instruction selection.
        """
        jax_backend.reauthenticate_view(anchor)
        if not jax_backend.is_route_device(anchor):
            raise CapabilityTargetNotObservedError(
                f"dtype probe requires physical {_selected_storage_name()} storage"
            )
        match dtype:
            case ElementDataType.BF16:
                scalar_type, expected = jnp.bfloat16, (0x4000, 0xC080, 0x3F80)
            case ElementDataType.FP16:
                scalar_type, expected = jnp.float16, (0x4000, 0xC400, 0x3C00)
            case ElementDataType.FP32:
                scalar_type, expected = jnp.float32, (0x40000000, 0xC0800000, 0x3F800000)
            case _:
                raise ValueError("dtype probe is outside the capability denominator")
        device = _selected_device(anchor)
        values = jax.device_put(np.asarray((1.0, -2.0, 0.5), dtype=scalar_type), device)
        result, compiler_text, files, options = _execute_retained_compilation(
            jax.jit(lambda operands: operands + operands).lower(values), (values,)
        )
        if result.dtype != values.dtype or result.devices() != values.devices():
            raise RuntimeError("dtype probe changed native storage dtype or selected device")
        payload = np.asarray(result).tobytes()
        words = tuple(
            int.from_bytes(payload[offset : offset + dtype.byte_count], "little")
            for offset in range(0, len(payload), dtype.byte_count)
        )
        jax_backend.reauthenticate_view(anchor)
        observation = ExecutedDTypeObservation(dtype, words, compiler_text, dtype, files, options)
        if words != expected:
            raise CapabilityStorageWitnessMismatchError(observation, expected)
        return observation

    def execute_matrix_probe(
        self, anchor: TensorView, dtype: ElementDataType
    ) -> ExecutedDTypeObservation:
        """Execute a native dot with FP32 accumulation and exact FP32 readback.

        The operands/results are exactly representable integers in every closed
        dtype. Neither a successful dot nor its HLO text proves library calls,
        emitted matrix instructions, finite-subnormal semantics or calibration.
        """
        jax_backend.reauthenticate_view(anchor)
        if not jax_backend.is_route_device(anchor):
            raise CapabilityTargetNotObservedError(
                f"matrix probe requires physical {_selected_storage_name()} storage"
            )
        match dtype:
            case ElementDataType.BF16:
                scalar_type = jnp.bfloat16
            case ElementDataType.FP16:
                scalar_type = jnp.float16
            case ElementDataType.FP32:
                scalar_type = jnp.float32
            case _:
                raise ValueError("matrix probe is outside the capability denominator")
        device = _selected_device(anchor)
        left = jax.device_put(np.asarray(((1.0, 2.0), (3.0, 4.0)), dtype=scalar_type), device)
        right = jax.device_put(np.asarray(((2.0, 0.0), (0.0, 2.0)), dtype=scalar_type), device)

        def matrix_product(left_value: jax.Array, right_value: jax.Array) -> jax.Array:
            return jax.lax.dot_general(
                left_value,
                right_value,
                (((1,), (0,)), ((), ())),
                precision=jax.lax.Precision.HIGHEST,
                preferred_element_type=jnp.float32,
            )

        result, compiler_text, files, options = _execute_retained_compilation(
            jax.jit(matrix_product).lower(left, right), (left, right)
        )
        if (
            result.dtype != np.dtype(np.float32)
            or result.shape != (2, 2)
            or result.devices() != left.devices()
        ):
            raise RuntimeError("matrix probe changed FP32 result storage or selected device")
        payload = np.asarray(result).tobytes()
        words = tuple(
            int.from_bytes(payload[offset : offset + 4], "little")
            for offset in range(0, len(payload), 4)
        )
        if words != (0x40000000, 0x40800000, 0x40C00000, 0x41000000):
            raise RuntimeError("matrix probe failed its exact FP32 stored-word observation")
        jax_backend.reauthenticate_view(anchor)
        return ExecutedDTypeObservation(
            dtype, words, compiler_text, ElementDataType.FP32, files, options
        )
