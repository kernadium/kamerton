"""Runner-owned private files for one closed optimizer artifact stage set."""

import hashlib
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Final, cast

from ...optimizer.artifact_ports import (
    OptimizerArtifactMember,
    OptimizerArtifactStageSet,
    OptimizerBoundedByteSink,
    OptimizerBoundedByteSource,
    _cleanup_all,
    _suppress_cleanup_failures,
)
from ...optimizer.ports import OptimizerError

_MAXIMUM_U64: Final = (1 << 64) - 1
_MAXIMUM_CHUNK_BYTE_COUNT: Final = 1 << 16
_MEMBERS: Final = frozenset(("descriptor", "state_tensorpack", "neuron_reset_generation_ledger"))


class _StageStorage:
    def __init__(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory(
            prefix="kamerton-optimizer-artifact-"
        )
        self.root = Path(self.temporary_directory.name)
        self.leases = 1
        self.discarded = False

    def acquire(self) -> None:
        if self.discarded:
            raise OptimizerError("optimizer artifact staging has been discarded")
        self.leases += 1

    def release(self) -> None:
        if self.leases == 0:
            return
        self.leases -= 1
        if self.leases == 0:
            self.discard()

    def discard(self) -> None:
        if self.discarded:
            return
        self.discarded = True
        self.leases = 0
        self.temporary_directory.cleanup()


class _BoundedMemberSink:
    def __init__(self, path: Path, maximum_byte_count: int) -> None:
        self._stream = path.open("xb")
        self._maximum_byte_count = maximum_byte_count
        self._byte_count = 0
        self._sha256 = hashlib.sha256()
        self.closed = False

    @property
    def byte_count(self) -> int:
        return self._byte_count

    @property
    def sha256(self) -> str:
        if not self.closed:
            raise OptimizerError("optimizer artifact member is not closed")
        return self._sha256.hexdigest()

    def write(self, payload: bytes | bytearray | memoryview, /) -> int:
        if self.closed:
            raise ValueError("I/O operation on closed optimizer artifact member")
        view = memoryview(payload)
        if len(view) > _MAXIMUM_CHUNK_BYTE_COUNT:
            raise OptimizerError("optimizer artifact write chunk exceeds 64 KiB")
        if self._byte_count + len(view) > self._maximum_byte_count:
            raise OptimizerError("optimizer artifact member exceeds its declared bound")
        written = self._stream.write(view)
        if type(written) is not int or not 0 < written <= len(view):
            raise OptimizerError("optimizer artifact member writer made no forward progress")
        self._sha256.update(view[:written])
        self._byte_count += written
        return written

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        self._stream.close()


class _BoundedFileSource:
    def __init__(self, storage: _StageStorage, path: Path, byte_count: int) -> None:
        storage.acquire()
        self._storage = storage
        self._path = path
        self._byte_count = byte_count
        self._closed = False

    @property
    def byte_count(self) -> int:
        return self._byte_count

    def open_source(self) -> BinaryIO:
        if self._closed or self._storage.discarded:
            raise OptimizerError("optimizer artifact source is closed")
        return self._path.open("rb")

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._storage.release()


@dataclass(slots=True)
class _Member:
    path: Path
    sink: _BoundedMemberSink
    sealed: bool = False


class RunnerOptimizerArtifactStageSet(OptimizerArtifactStageSet):
    """Keep exactly three private members hidden until one complete verification."""

    def __init__(self) -> None:
        self._storage = _StageStorage()
        self._members: dict[OptimizerArtifactMember, _Member] = {}
        self._completed = False
        self._aborted = False

    def open_member(
        self,
        member: OptimizerArtifactMember,
        maximum_byte_count: int,
    ) -> OptimizerBoundedByteSink:
        if self._completed or self._aborted or member not in _MEMBERS or member in self._members:
            raise OptimizerError("optimizer artifact member cannot be opened")
        if type(maximum_byte_count) is not int or not 1 <= maximum_byte_count <= _MAXIMUM_U64:
            raise OptimizerError("optimizer artifact member bound must be positive unsigned u64")
        path = self._storage.root / member
        sink = _BoundedMemberSink(path, maximum_byte_count)
        self._members[member] = _Member(path=path, sink=sink)
        return sink

    def seal(self, member: OptimizerArtifactMember) -> str:
        staged = self._members.get(member)
        if self._completed or self._aborted or staged is None or staged.sealed:
            raise OptimizerError("optimizer artifact member cannot be sealed")
        if not staged.sink.closed or staged.sink.byte_count == 0:
            raise OptimizerError("optimizer artifact member must be closed and nonempty")
        staged.sealed = True
        return staged.sink.sha256

    def reopen(self, member: OptimizerArtifactMember) -> OptimizerBoundedByteSource:
        staged = self._members.get(member)
        if self._completed or self._aborted or staged is None or not staged.sealed:
            raise OptimizerError("optimizer artifact member is not sealed")
        return _BoundedFileSource(
            self._storage,
            staged.path,
            staged.sink.byte_count,
        )

    def complete(self) -> None:
        if self._completed or self._aborted:
            raise OptimizerError("optimizer artifact stage set cannot complete twice")
        if set(self._members) != _MEMBERS or any(
            not member.sealed for member in self._members.values()
        ):
            raise OptimizerError("optimizer artifact stage set is incomplete")
        self._completed = True
        self._storage.release()

    def abort(self) -> None:
        if self._aborted:
            return
        if self._completed:
            raise OptimizerError("completed optimizer artifact stage set cannot be aborted")
        self._aborted = True
        self._completed = False
        cleanups = [member.sink.close for member in self._members.values()]
        cleanups.append(self._storage.discard)
        self._members.clear()
        _cleanup_all(*cleanups)

    def __del__(self) -> None:
        if not self._completed and not self._aborted:
            _suppress_cleanup_failures(self.abort)


def runner_optimizer_artifact_stage_set() -> OptimizerArtifactStageSet:
    """Create the runner's private-file implementation of the optimizer-owned port."""

    return cast(OptimizerArtifactStageSet, RunnerOptimizerArtifactStageSet())


__all__ = ["runner_optimizer_artifact_stage_set"]
