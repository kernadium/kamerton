"""Receipt-value custody for the original Python-family optimizer program composition.

Native engines retain constructors, execution ports, exact view types, and typed errors.
Every program output is a contiguous zero-offset row-major view. This owner reads
returned signatures only; it performs no optimizer math.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from kamerton_python_shared.data_type.storage import (
    ExpectedParameterShape,
    ParameterStorage,
    TensorViewClass,
    parameter_storage_matches,
)

_VIEW_CLASS = TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR


class _Storage[Identity](ParameterStorage, Protocol):
    @property
    def storage_identity(self) -> Identity: ...


class _OutputSpec(Protocol):
    @property
    def role(self) -> str: ...

    @property
    def shape(self) -> ExpectedParameterShape: ...

    @property
    def element_dtype(self) -> object: ...


class _ProgramSignature(Protocol):
    @property
    def output_specs(self) -> tuple[_OutputSpec, ...]: ...


class _CompletedProgram[View](Protocol):
    @property
    def tensor_views(self) -> tuple[View, ...]: ...

    @property
    def completed(self) -> bool: ...

    @property
    def request(self) -> object: ...


@dataclass(frozen=True, slots=True)
class ProgramReceiptRefusals:
    error_type: type[Exception]
    mismatch: Callable[[str], Exception]
    alias: Callable[[str], Exception]


def require_program_echo[View](
    receipt: _CompletedProgram[View],
    request: _ProgramSignature,
    mismatch_message: str,
    refusal: Callable[[str], Exception],
) -> tuple[View, ...]:
    """Read exact echo/arity inside the caller's unchanged native exception boundary."""

    outputs = receipt.tensor_views
    if (
        receipt.completed is not True
        or receipt.request is not request
        or type(outputs) is not tuple
        or len(outputs) != len(request.output_specs)
    ):
        raise refusal(mismatch_message)
    return outputs


@dataclass(frozen=True, slots=True)
class ProgramReceiptReader[View, Identity]:
    view_type: type[View]
    read_descriptor: Callable[[View], _Storage[Identity]]
    failures: ProgramReceiptRefusals
    # Preserve the native reader's original access sequence, not a new admission option.
    retain_checked_identity: bool = True

    def authenticate(
        self,
        receipt: _CompletedProgram[View],
        request: _ProgramSignature,
        occupied: set[Identity],
    ) -> tuple[View, ...]:
        """Retain exact echo/arity/signature/freshness ordering and the original catch set."""

        try:
            outputs = require_program_echo(
                receipt,
                request,
                "optimizer device receipt differs from its exact request",
                self.failures.mismatch,
            )
            for output, spec in zip(outputs, request.output_specs, strict=True):
                descriptor = self.read_descriptor(output)
                if type(output) is not self.view_type or not parameter_storage_matches(
                    descriptor, spec.shape, spec.element_dtype, _VIEW_CLASS
                ):
                    raise self.failures.mismatch(
                        f"optimizer device output {spec.role} differs from its signature"
                    )
                identity = descriptor.storage_identity
                if identity in occupied:
                    raise self.failures.alias("optimizer program output does not own fresh storage")
                occupied.add(
                    identity if self.retain_checked_identity else descriptor.storage_identity
                )
            return outputs
        except self.failures.error_type:
            raise
        except (AttributeError, TypeError, ValueError) as error:
            raise self.failures.mismatch("optimizer device receipt is incomplete") from error


@dataclass(frozen=True, slots=True)
class ResetProgramReceiptReader[View, Identity]:
    view_type: type[View]
    read_descriptor: Callable[[View], _Storage[Identity]]
    error_type: type[Exception]
    refusal: Callable[[str], Exception]

    def require(
        self,
        receipt: _CompletedProgram[View],
        request: _ProgramSignature,
        occupied: set[Identity],
    ) -> None:
        """Keep reset's combined fresh-signature refusal, distinct from apply's alias class."""

        try:
            outputs = require_program_echo(
                receipt,
                request,
                "optimizer reset receipt differs from its exact request",
                self.refusal,
            )
            for output, spec in zip(outputs, request.output_specs, strict=True):
                descriptor = self.read_descriptor(output)
                if (
                    type(output) is not self.view_type
                    or not parameter_storage_matches(
                        descriptor, spec.shape, spec.element_dtype, _VIEW_CLASS
                    )
                    or descriptor.storage_identity in occupied
                ):
                    raise self.refusal(
                        f"optimizer reset output {spec.role} differs from its fresh signature"
                    )
                occupied.add(descriptor.storage_identity)
        except self.error_type:
            raise
        except (AttributeError, TypeError, ValueError) as error:
            raise self.refusal("optimizer reset program receipt is incomplete") from error


class ParameterSnapshotPort[Plan, Snapshot](Protocol):
    """One typed snapshot port; native engines bind their own plan and snapshot classes."""

    def snapshot(self, parameter_plan: Plan) -> Snapshot: ...


class UniformAllocationOperations[Request, Receipt](Protocol):
    """Materialize fresh uniform optimizer storage without receiving optimizer policy."""

    def materialize_fresh_uniform_view(self, request: Request) -> Receipt: ...


class PersistenceTransferOperations[
    DownloadRequest,
    DownloadReceipt,
    UploadRequest,
    UploadReceipt,
](Protocol):
    """Transfer explicit authenticated optimizer state without interpreting its layout."""

    def download_explicit_state_view(self, request: DownloadRequest) -> DownloadReceipt: ...

    def upload_authenticated_state_view(self, request: UploadRequest) -> UploadReceipt: ...


class ResetDeviceOperations[UploadRequest, UploadReceipt, ProgramRequest, ProgramReceipt](Protocol):
    """One typed reset port shape; every engine binds and owns its actual native operations."""

    def upload_authenticated_state_view(self, request: UploadRequest) -> UploadReceipt: ...

    def execute_optimizer_reset_program(self, request: ProgramRequest) -> ProgramReceipt: ...
