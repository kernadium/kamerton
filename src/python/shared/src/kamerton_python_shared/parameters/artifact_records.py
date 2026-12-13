"""Captured parameter wire records; registry custody imports no artifact codec concerns."""

import hmac
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from io import BytesIO
from typing import BinaryIO, ClassVar, Protocol, Self

import numpy as np
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.tensorpack import (
    TensorDType,
    TensorPackStagedSink,
    TensorPackWriteReceipt,
    TensorRecordSource,
)
from kamerton_python_shared.configuration.metadata import ParameterDescriptor
from kamerton_python_shared.data_type.storage import SourceSnapshotFailure, capture_source_snapshot
from kamerton_python_shared.graph.records import ImmutableGraphResult, _ParameterGeneration
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class ParameterHostCapture[View]:
    """Copy through the native reader, then retain exactly its finite FP32 storage bytes."""

    copy_to_host: Callable[[View], object]
    invalid: Callable[[str], Exception]
    nonfinite: Callable[[str], Exception]
    allocation_failed: Callable[[str], Exception]
    native_error: type[Exception]
    capture_errors: tuple[type[Exception], ...]

    def capture(
        self,
        view: View,
        dimensions: tuple[int, ...],
        byte_count: int,
        name: str,
    ) -> tuple[NDArray[np.float32], bytes]:
        try:
            captured = np.asarray(self.copy_to_host(view))
            if captured.dtype != np.dtype(np.float32) or captured.shape != dimensions:
                raise self.invalid(f"engine parameter {name} changed dtype or shape during capture")
            if not bool(np.isfinite(captured).all()):
                raise self.nonfinite(f"engine parameter {name} contains a nonfinite value")
            payload = captured.astype("<f4", copy=False).tobytes(order="C")
            if len(payload) != byte_count:
                raise self.invalid(f"engine parameter {name} changed extent during capture")
            stable: NDArray[np.float32] = np.frombuffer(payload, dtype="<f4").reshape(dimensions)
            return stable, payload
        except self.native_error:
            raise
        except MemoryError as error:
            raise self.allocation_failed(
                f"engine parameter {name} host snapshot allocation failed"
            ) from error
        except self.capture_errors as error:
            raise self.invalid(f"engine parameter {name} could not be captured exactly") from error


class _ArtifactIdentity(Protocol):
    @property
    def byte_count(self) -> int: ...

    @property
    def sha256(self) -> str: ...

    @property
    def parameter_generation_id(self) -> str: ...


@dataclass(frozen=True, slots=True)
class ParameterArtifactSnapshot[Artifact: _ArtifactIdentity]:
    """Capture a data-only artifact through exact native construction and catch boundaries."""

    artifact_type: type[Artifact]
    fingerprint: Callable[[Artifact], str]
    construct: Callable[[int, str, str, str], Artifact]
    refusal: Callable[[str], Exception]
    exact_message: str
    failures: tuple[SourceSnapshotFailure, ...]

    def capture(self, artifact: object) -> Artifact:
        if type(artifact) is not self.artifact_type:
            raise self.refusal(self.exact_message)

        def copy_fields() -> Artifact:
            return self.construct(
                artifact.byte_count,
                artifact.sha256,
                artifact.parameter_generation_id,
                self.fingerprint(artifact),
            )

        # Compose only the named native catch sets. An unlisted error still propagates.
        read: Callable[[], Artifact] = copy_fields
        for failure in reversed(self.failures):
            previous = read
            read = partial(capture_source_snapshot, previous, failure)
        return read()


def captured_parameter_record_sources(
    captured: tuple[tuple[ParameterDescriptor, bytes], ...],
    allocation_refusal: Callable[[str], Exception],
    invalid_refusal: Callable[[str], Exception],
) -> tuple[TensorRecordSource, ...]:
    """Project already-captured bytes; no native capture or admission happens here."""

    try:
        return tuple(
            TensorRecordSource(
                name=descriptor.name.canonical_name,
                dtype=TensorDType.FP32,
                shape=descriptor.shape.dimensions,
                payload_byte_count=len(payload),
                open_payload=partial(BytesIO, payload),
            )
            for descriptor, payload in captured
        )
    except MemoryError as error:
        raise allocation_refusal("engine-state TensorPack source allocation failed") from error
    except (CanonicalReferenceError, TypeError, ValueError) as error:
        raise invalid_refusal("engine-state snapshot could not form TensorPack sources") from error


class ParameterArtifactPublishingSink[Artifact]:
    """Publish before retaining a native-created artifact; never construct native authority."""

    def __init__(
        self,
        destination: TensorPackStagedSink,
        create_artifact: Callable[[TensorPackWriteReceipt], Artifact],
    ) -> None:
        self._destination = destination
        self._create_artifact = create_artifact
        self._artifact: Artifact | None = None

    def open_staging(self) -> BinaryIO:
        return self._destination.open_staging()

    def open_staged_source(self) -> BinaryIO:
        return self._destination.open_staged_source()

    def publish_create_once(self, receipt: TensorPackWriteReceipt) -> None:
        candidate = self._create_artifact(receipt)
        self._destination.publish_create_once(receipt)
        self._artifact = candidate

    def abort(self) -> None:
        self._destination.abort()

    @property
    def artifact(self) -> Artifact:
        if self._artifact is None:
            raise RuntimeError("TensorPack writer returned without publishing an artifact")
        return self._artifact


class EngineStateLoadFields[Parameters: _ParameterGeneration, Artifact: _ParameterGeneration](
    ImmutableGraphResult
):
    """Publish the exact engine-bound registry/artifact pair after its existing generation join."""

    __slots__ = ()
    _artifact: Artifact
    _parameters: Parameters
    _parameter_type: ClassVar[type[object]]
    _artifact_type: ClassVar[type[object]]
    _construction_message: ClassVar[str]
    _boundary_message: ClassVar[str]
    _generation_message: ClassVar[str]

    def __init__(self) -> None:
        raise TypeError(self._construction_message)

    @property
    def parameters(self) -> Parameters:
        return self._parameters

    @property
    def artifact(self) -> Artifact:
        return self._artifact

    @classmethod
    def _create(cls, parameters: Parameters, artifact: Artifact) -> Self:
        if type(parameters) is not cls._parameter_type or type(artifact) is not cls._artifact_type:
            raise TypeError(cls._boundary_message)
        if not hmac.compare_digest(
            parameters.parameter_generation_id, artifact.parameter_generation_id
        ):
            raise ValueError(cls._generation_message)
        result = object.__new__(cls)
        object.__setattr__(result, "_parameters", parameters)
        object.__setattr__(result, "_artifact", artifact)
        return result
