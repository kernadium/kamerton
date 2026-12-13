"""Optimizer-owned bounded I/O ports for one closed state artifact set."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from typing import BinaryIO, Literal, Protocol, runtime_checkable

type OptimizerArtifactMember = Literal[
    "descriptor",
    "state_tensorpack",
    "neuron_reset_generation_ledger",
]


@runtime_checkable
class OptimizerBoundedByteSource(Protocol):
    """Expose one exact u64 byte extent through independently reopened bounded reads."""

    @property
    def byte_count(self) -> int:
        """Return the exact unsigned-u64 source extent."""
        ...

    def open_source(self) -> BinaryIO:
        """Open a fresh readable pass positioned at byte offset zero."""
        ...

    def close(self) -> None:
        """Idempotently release private storage after its one-operation lifetime."""
        ...


@runtime_checkable
class OptimizerBoundedByteSink(Protocol):
    """Accept bounded chunks for one u64-capped private artifact member."""

    def write(self, payload: bytes | bytearray | memoryview, /) -> int:
        """Append one bounded chunk and return the exact written count."""
        ...

    def close(self) -> None:
        """Close the private writer without exposing its member."""
        ...


@runtime_checkable
class OptimizerArtifactStageSet(Protocol):
    """Privately stage exactly the descriptor, state, and ledger members."""

    def open_member(
        self,
        member: OptimizerArtifactMember,
        maximum_byte_count: int,
    ) -> OptimizerBoundedByteSink:
        """Open the sole bounded writer for one not-yet-staged member."""
        ...

    def seal(self, member: OptimizerArtifactMember) -> str:
        """Seal one member and return the lowercase SHA-256 observed while writing."""
        ...

    def reopen(self, member: OptimizerArtifactMember) -> OptimizerBoundedByteSource:
        """Return a repeatable bounded source for one sealed private member."""
        ...

    def complete(self) -> None:
        """Expose the exact three-member set only after caller verification."""
        ...

    def abort(self) -> None:
        """Idempotently discard every private member without exposing a partial set."""
        ...


def _cleanup_all(*cleanups: Callable[[], None]) -> None:
    """Attempt every cleanup and expose the first failure only after all were attempted."""

    first_error: BaseException | None = None
    for cleanup in cleanups:
        try:
            cleanup()
        except BaseException as error:
            first_error = first_error or error
    if first_error is not None:
        raise first_error


def _suppress_cleanup_failures(*cleanups: Callable[[], None]) -> None:
    for cleanup in cleanups:
        with suppress(BaseException):
            cleanup()


@contextmanager
def _cleanup_scope(*cleanups: Callable[[], None]) -> Iterator[None]:
    """Run all cleanups, preserving an active operation failure or cancellation."""

    try:
        yield
    except BaseException:
        _suppress_cleanup_failures(*cleanups)
        raise
    else:
        _cleanup_all(*cleanups)


__all__ = [
    "OptimizerArtifactMember",
    "OptimizerArtifactStageSet",
    "OptimizerBoundedByteSink",
    "OptimizerBoundedByteSource",
]
