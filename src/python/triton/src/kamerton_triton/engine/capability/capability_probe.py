"""Physical Triton probes and runtime-attribute observations for capability snapshots."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Final, Protocol

from kamerton_python_shared.capability.answer import CapabilityValue

from kamerton_triton.data_type import ElementDataType, TensorView, TensorViewError

from .capability_identity import CapabilitySnapshotError

# NUMERICS-001 invariants[7]: the one contraction route an executed probe may attest, read back
# from compiled metadata whose resolved fusion option is False.
STRICT_CONTRACTION_POLICY: Final = "forbid"
CAPABILITY_DTYPE_DENOMINATOR: Final = (
    ElementDataType.BF16,
    ElementDataType.FP32,
)

_LOWER_HEXADECIMAL_DIGITS = frozenset("0123456789abcdef")
_SHA256_HEXADECIMAL_COUNT = 64


@dataclass(frozen=True, slots=True)
class CapabilityRuntimeDeviceProperties:
    """Capability fields observed directly from one selected runtime device."""

    target_identity_value: str
    compute_unit_count: int | None
    wave_width: int | None
    shared_memory_per_block: int | None
    l2_cache_total_bytes: int | None
    l1_cache_total_bytes: int | None = None
    llc_cache_total_bytes: int | None = None
    l1_cache_line_bytes: int | None = None
    l2_cache_line_bytes: int | None = None
    llc_cache_line_bytes: int | None = None

    def __post_init__(self) -> None:
        if (
            type(self.target_identity_value) is not str
            or not self.target_identity_value
            or any(character.isspace() for character in self.target_identity_value)
        ):
            raise RuntimeError("runtime target identity must be one nonempty token")
        values = (
            self.compute_unit_count,
            self.wave_width,
            self.shared_memory_per_block,
            self.l2_cache_total_bytes,
            self.l1_cache_total_bytes,
            self.llc_cache_total_bytes,
            self.l1_cache_line_bytes,
            self.l2_cache_line_bytes,
            self.llc_cache_line_bytes,
        )
        if any(value is not None and (type(value) is not int or value <= 0) for value in values):
            raise RuntimeError("exposed capability runtime integers must be positive")


class CapabilityProofUnavailableError(RuntimeError):
    """A named vendor compile/runtime failure did not produce an observation."""

    def __init__(self, error: Exception) -> None:
        self.failure_code = type(error).__name__
        super().__init__(f"{self.failure_code}: {error}")


class CapabilityStorageWitnessMismatchError(RuntimeError):
    """Retain a completed compiled probe and its actual failing storage readback."""

    def __init__(self, compiled_kernel: object, words: tuple[int, ...], flag: int) -> None:
        if words == (0,) and flag == 0:
            raise ValueError("a reproducing storage witness cannot be classified false")
        super().__init__("capability probe did not reproduce exact positive zero")
        self.compiled_kernel = compiled_kernel
        self.words = words
        self.flag = flag


class CapabilityProbeOperations(Protocol):
    """Physical probe execution the engine borrows from its backend adapter.

    ARCH-001 keeps engine -> backend_adapter illegal: the runner supplies the backend's
    implementation, which allocates, launches and synchronizes. The engine keeps every
    observation rule and composes the evidence.
    """

    def reauthenticate_view(self, view: TensorView) -> None:
        """Recheck one borrowed binding before descriptor-derived device addressing."""
        ...

    def has_executable_gpu_device(self, view: TensorView) -> bool:
        """Return whether the binding has an executable GPU device."""
        ...

    def observe_capability_runtime_device(
        self, view: TensorView
    ) -> CapabilityRuntimeDeviceProperties:
        """Query only the attributes the runtime exposes for the authenticated binding."""
        ...

    def execute_vector_probe(self, device_anchor: TensorView, dtype: ElementDataType) -> object:
        """Launch the vector probe, verify its exact zero result, return the compiled kernel."""
        ...

    def execute_gemm_probe(self, device_anchor: TensorView, dtype: ElementDataType) -> object:
        """Launch the GEMM probe, verify its zero result, return the compiled kernel."""
        ...


@dataclass(frozen=True, slots=True)
class ExecutedKernelProbe:
    """One attempted physical kernel execution and its returned compiler metadata."""

    executed: bool
    kernel_identity_sha256: str | None
    runtime_backend: str | None
    runtime_version: str | None
    wave_width: int | None
    shared_memory_bytes: int | None
    matrix_instruction_non_k_dimension: int | None
    failure_code: str | None
    # NUMERICS-001 invariants[7]: the contraction route read back from the compiled kernel.
    contraction_policy: str | None = None
    failed_output_words: tuple[int, ...] | None = None
    failed_nonfinite_flag: int | None = None
    failure_detail: str | None = None

    def __post_init__(self) -> None:
        self._validate_storage_witness()
        if self.failure_detail is not None and (
            self.executed or type(self.failure_detail) is not str or not self.failure_detail.strip()
        ):
            raise CapabilitySnapshotError("unavailable proof detail requires a failed observation")
        if type(self.executed) is not bool:
            raise CapabilitySnapshotError("kernel probe execution state must be boolean")
        if self.executed and self.contraction_policy != STRICT_CONTRACTION_POLICY:
            raise CapabilitySnapshotError(
                "executed kernel probe did not compile under the forbidden contraction policy"
            )
        if self.executed:
            if (
                not _is_sha256(self.kernel_identity_sha256)
                or not _is_identity(self.runtime_backend)
                or not _is_identity(self.runtime_version)
                or not _is_positive_integer(self.wave_width)
                or not _is_nonnegative_integer(self.shared_memory_bytes)
                or not _is_nonnegative_integer(self.matrix_instruction_non_k_dimension)
                or self.failure_code is not None
            ):
                raise CapabilitySnapshotError("executed kernel probe metadata is incomplete")
        elif (
            self.kernel_identity_sha256 is not None
            or self.runtime_backend is not None
            or self.runtime_version is not None
            or self.wave_width is not None
            or self.shared_memory_bytes is not None
            or self.matrix_instruction_non_k_dimension is not None
            or self.contraction_policy is not None
            or not _is_identity(self.failure_code)
        ):
            raise CapabilitySnapshotError("failed kernel probe fields are incomplete or mixed")

    def _validate_storage_witness(self) -> None:
        if self.failed_output_words is None and self.failed_nonfinite_flag is None:
            return
        if (
            not self.executed
            or type(self.failed_output_words) is not tuple
            or not self.failed_output_words
            or any(type(word) is not int or word < 0 for word in self.failed_output_words)
            or type(self.failed_nonfinite_flag) is not int
            or self.failed_nonfinite_flag < 0
            or (self.failed_output_words == (0,) and self.failed_nonfinite_flag == 0)
        ):
            raise CapabilitySnapshotError("failed storage witness must retain actual readback")

    def evidence_document(self) -> dict[str, object]:
        """Return the closed JSON-ready probe observation."""

        if not self.executed:
            document: dict[str, object] = {
                "executed": False,
                "failure_code": self.failure_code,
            }
            if self.failure_detail is not None:
                document["failure_detail"] = self.failure_detail
            return document
        document = {
            "contraction_policy": self.contraction_policy,
            "executed": True,
            "kernel_identity_sha256": self.kernel_identity_sha256,
            "matrix_instruction_non_k_dimension": self.matrix_instruction_non_k_dimension,
            "runtime_backend": self.runtime_backend,
            "runtime_version": self.runtime_version,
            "shared_memory_bytes": self.shared_memory_bytes,
            "wave_width": self.wave_width,
            "zero_result_verified": self.failed_output_words is None,
        }
        if self.failed_output_words is not None:
            document.update(
                output_words=list(self.failed_output_words),
                nonfinite_flag=self.failed_nonfinite_flag,
                expected_output_words=[0],
            )
        return document


@dataclass(frozen=True, slots=True)
class DTypeProbeObservation:
    """Independent vector and GEMM observations for one dtype."""

    dtype: ElementDataType
    vector_probe: ExecutedKernelProbe
    gemm_probe: ExecutedKernelProbe

    def __post_init__(self) -> None:
        if self.dtype not in CAPABILITY_DTYPE_DENOMINATOR:
            raise CapabilitySnapshotError("dtype probe is outside the capability denominator")
        if type(self.vector_probe) is not ExecutedKernelProbe:
            raise CapabilitySnapshotError("vector probe must be an exact observation")
        if type(self.gemm_probe) is not ExecutedKernelProbe:
            raise CapabilitySnapshotError("GEMM probe must be an exact observation")

    @property
    def type_present(self) -> CapabilityValue:
        """A type is present only when its exact vector storage probe executed."""

        if not self.vector_probe.executed:
            return "not_claimed"
        return self.vector_probe.failed_output_words is None

    @property
    def library_accelerated(self) -> CapabilityValue:
        """The admitted GEMM route is a project-owned Triton kernel, never a library claim."""

        return "not_claimed"

    @property
    def native_matrix_core_on_this_device(self) -> CapabilityValue:
        """The admitted GEMM probe claims no matrix mechanism or matrix instruction row."""

        return "not_claimed"

    def missing_proof(self, kind: str) -> str | None:
        """Name only this engine's absent evidence; no generic failure proves a negative."""
        if kind == "type_present":
            return (
                None
                if self.vector_probe.executed
                else (
                    f"{self.dtype.identifier}: probe failed "
                    f"({self.vector_probe.failure_detail or self.vector_probe.failure_code}); "
                    "type absence unproven"
                )
            )
        if kind == "library_accelerated":
            return f"{self.dtype.identifier}: full library-use/non-use proof absent"
        if kind == "native_matrix_core_on_this_device":
            return f"{self.dtype.identifier}: full device instruction and native tile proof absent"
        raise CapabilitySnapshotError("unknown dtype capability kind")


@dataclass(frozen=True, slots=True)
class CapabilityProbeObservations:
    """All private physical observations needed to compose one immutable snapshot."""

    runtime_device: CapabilityRuntimeDeviceProperties
    dtype_probes: tuple[DTypeProbeObservation, ...]

    def __post_init__(self) -> None:
        if type(self.runtime_device) is not CapabilityRuntimeDeviceProperties:
            raise CapabilitySnapshotError("runtime device properties must be exact")
        if tuple(probe.dtype for probe in self.dtype_probes) != CAPABILITY_DTYPE_DENOMINATOR:
            raise CapabilitySnapshotError("dtype probes must preserve the complete denominator")


def execute_capability_probes(
    device_anchor: TensorView, probe_operations: CapabilityProbeOperations
) -> CapabilityProbeObservations:
    """Execute all dtype kernels and runtime queries on one reauthenticated physical device."""

    if type(device_anchor) is not TensorView:
        raise CapabilitySnapshotError("capability query requires an exact TensorView anchor")
    try:
        probe_operations.reauthenticate_view(device_anchor)
        if not probe_operations.has_executable_gpu_device(device_anchor):
            raise CapabilitySnapshotError("capability query requires an executable GPU anchor")
        runtime_device = probe_operations.observe_capability_runtime_device(device_anchor)
    except CapabilitySnapshotError:
        raise
    except (AttributeError, RuntimeError, TensorViewError) as error:
        raise CapabilitySnapshotError("capability device observation failed") from error
    dtype_probes = tuple(
        DTypeProbeObservation(
            dtype,
            _attempt_probe(probe_operations.execute_vector_probe, device_anchor, dtype),
            _attempt_probe(probe_operations.execute_gemm_probe, device_anchor, dtype),
        )
        for dtype in CAPABILITY_DTYPE_DENOMINATOR
    )
    try:
        probe_operations.reauthenticate_view(device_anchor)
    except (AttributeError, TypeError, TensorViewError) as error:
        raise CapabilitySnapshotError("capability device anchor changed during probing") from error
    return CapabilityProbeObservations(runtime_device, dtype_probes)


def _attempt_probe(
    execute: Callable[[TensorView, ElementDataType], object],
    device_anchor: TensorView,
    dtype: ElementDataType,
) -> ExecutedKernelProbe:
    try:
        return _executed_probe(execute(device_anchor, dtype))
    except CapabilityStorageWitnessMismatchError as error:
        return replace(
            _executed_probe(error.compiled_kernel),
            failed_output_words=error.words,
            failed_nonfinite_flag=error.flag,
        )
    except (CapabilitySnapshotError, MemoryError):
        raise
    except (OSError, NotImplementedError, CapabilityProofUnavailableError) as error:
        return _failed_probe(error)


def _executed_probe(compiled_kernel: object) -> ExecutedKernelProbe:
    metadata = getattr(compiled_kernel, "metadata", None)
    kernel_identity = getattr(metadata, "hash", None)
    runtime_backend = getattr(metadata, "backend_name", None)
    runtime_version = getattr(metadata, "triton_version", None)
    wave_width = getattr(metadata, "warp_size", None)
    shared_memory_bytes = getattr(metadata, "shared", None)
    matrix_non_k_dimension = getattr(metadata, "matrix_instr_nonkdim", None)
    # The executed route, not the launch label: only a compiled "enable_fp_fusion is False"
    # attests the forbidden contraction policy.
    fusion = getattr(metadata, "enable_fp_fusion", None)
    return ExecutedKernelProbe(
        True,
        kernel_identity,
        runtime_backend,
        runtime_version,
        wave_width,
        shared_memory_bytes,
        matrix_non_k_dimension,
        None,
        STRICT_CONTRACTION_POLICY if fusion is False else None,
    )


def _failed_probe(error: Exception) -> ExecutedKernelProbe:
    failure_code = (
        error.failure_code
        if isinstance(error, CapabilityProofUnavailableError)
        else type(error).__name__
    )
    if not failure_code:
        failure_code = "unknown_probe_failure"
    return ExecutedKernelProbe(
        False,
        None,
        None,
        None,
        None,
        None,
        None,
        failure_code,
        failure_detail=str(error) if isinstance(error, CapabilityProofUnavailableError) else None,
    )


def _is_sha256(value: object) -> bool:
    return (
        type(value) is str
        and len(value) == _SHA256_HEXADECIMAL_COUNT
        and all(character in _LOWER_HEXADECIMAL_DIGITS for character in value)
    )


def _is_identity(value: object) -> bool:
    return (
        type(value) is str and bool(value) and not any(character.isspace() for character in value)
    )


def _is_positive_integer(value: object) -> bool:
    return type(value) is int and value > 0


def _is_nonnegative_integer(value: object) -> bool:
    return type(value) is int and value >= 0


__all__ = [
    "CAPABILITY_DTYPE_DENOMINATOR",
    "STRICT_CONTRACTION_POLICY",
    "CapabilityProbeObservations",
    "CapabilityProbeOperations",
    "CapabilityRuntimeDeviceProperties",
    "DTypeProbeObservation",
    "ExecutedKernelProbe",
    "execute_capability_probes",
]
