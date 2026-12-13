"""Lifecycle and bounded-port edge proofs for runner optimizer artifact staging."""

from __future__ import annotations

from pathlib import Path
from typing import cast

import pytest

from kamerton_canonical.optimizer.artifact_ports import OptimizerArtifactMember
from kamerton_canonical.optimizer.ports import OptimizerError
from kamerton_canonical.runner.optimizer_composition import optimizer_artifact_stage as stage_core

_SHA256_HEX_LENGTH = 64


class _WriteValue:
    def __init__(self, value: object) -> None:
        self.value = value

    def write(self, _payload: memoryview, /) -> object:
        return self.value

    def close(self) -> None:
        pass


def _sealed_member(
    stage: stage_core.RunnerOptimizerArtifactStageSet,
    member: OptimizerArtifactMember = "descriptor",
) -> None:
    sink = stage.open_member(member, 4)
    assert sink.write(b"x") == 1
    sink.close()
    assert len(stage.seal(member)) == _SHA256_HEX_LENGTH


def _complete_stage() -> stage_core.RunnerOptimizerArtifactStageSet:
    stage = stage_core.RunnerOptimizerArtifactStageSet()
    for member in ("descriptor", "state_tensorpack", "neuron_reset_generation_ledger"):
        _sealed_member(stage, member)
    stage.complete()
    return stage


class WhenPrivateStageStorageChangesLeaseState:
    def should_make_release_idempotent_at_zero(self) -> None:
        # Given: one private stage storage with its initial owner lease
        storage = stage_core._StageStorage()

        # When: its final lease and then the already-zero lease are released
        storage.release()
        storage.release()

        # Then: it remains discarded with no negative lease count
        assert storage.discarded
        assert storage.leases == 0

    def should_make_discard_idempotent(self) -> None:
        # Given: one private stage storage that is already discarded
        storage = stage_core._StageStorage()
        storage.discard()

        # When: discard is requested again
        storage.discard()

        # Then: it remains discarded with no retained lease
        assert storage.discarded
        assert storage.leases == 0

    def should_refuse_acquisition_after_private_storage_is_discarded(self) -> None:
        # Given: a discarded private stage
        storage = stage_core._StageStorage()
        storage.discard()

        # When: another source lease is requested
        # Then: discarded files cannot be resurrected
        with pytest.raises(OptimizerError, match="staging has been discarded"):
            storage.acquire()


class WhenABoundedMemberSinkViolatesItsWriteContract:
    def should_require_close_before_digest(self, tmp_path: Path) -> None:
        # Given: one newly opened bounded member sink
        sink = stage_core._BoundedMemberSink(tmp_path / "member", 4)

        # When: digest is requested too early
        # Then: the unsealed member refuses
        with pytest.raises(OptimizerError, match="member is not closed"):
            _ = sink.sha256
        sink.close()

    def should_refuse_write_after_close(self, tmp_path: Path) -> None:
        # Given: one closed bounded member sink
        sink = stage_core._BoundedMemberSink(tmp_path / "member", 4)
        sink.close()

        # When: another byte is written
        # Then: the closed stream refuses
        with pytest.raises(ValueError, match="closed optimizer artifact member"):
            sink.write(b"x")

    def should_refuse_an_oversized_chunk(self, tmp_path: Path) -> None:
        # Given: one sink whose member bound exceeds the fixed 64 KiB chunk ceiling
        sink = stage_core._BoundedMemberSink(tmp_path / "chunk", 1 << 17)

        # When: one write crosses the chunk ceiling
        # Then: it refuses before publication
        with pytest.raises(OptimizerError, match="chunk exceeds 64 KiB"):
            sink.write(b"x" * ((1 << 16) + 1))
        sink.close()

    def should_refuse_an_oversized_member_extent(self, tmp_path: Path) -> None:
        # Given: one sink with a one-byte declared member bound
        sink = stage_core._BoundedMemberSink(tmp_path / "bound", 1)

        # When: one write crosses the declared member extent
        # Then: it refuses before publication
        with pytest.raises(OptimizerError, match="exceeds its declared bound"):
            sink.write(b"xx")
        sink.close()

    @pytest.mark.parametrize(
        "written",
        (
            pytest.param(None, id="none"),
            pytest.param(False, id="boolean"),
            pytest.param(0, id="zero"),
            pytest.param(2, id="oversized"),
        ),
    )
    def should_refuse_a_nonprogressing_native_writer(self, written: object, tmp_path: Path) -> None:
        # Given: a bounded sink whose private stream returns an invalid count
        sink = stage_core._BoundedMemberSink(tmp_path / f"member-{written!r}", 4)
        original = sink._stream
        original.close()
        object.__setattr__(sink, "_stream", _WriteValue(written))

        # When: one byte is written
        # Then: the private writer cannot advance its digest or extent dishonestly
        with pytest.raises(OptimizerError, match="made no forward progress"):
            sink.write(b"x")
        sink.close()


class WhenABoundedFileSourceChangesLeaseState:
    def should_make_repeated_close_idempotent(self) -> None:
        # Given: a file source holding one stage-storage lease
        storage = stage_core._StageStorage()
        path = storage.root / "member"
        path.write_bytes(b"x")
        source = stage_core._BoundedFileSource(storage, path, 1)

        # When: the source closes twice
        source.close()
        source.close()

        # Then: the lease releases exactly once
        assert storage.leases == 1
        storage.release()

    def should_refuse_open_after_close(self) -> None:
        # Given: a file source that has already been closed
        storage = stage_core._StageStorage()
        path = storage.root / "member"
        path.write_bytes(b"x")
        source = stage_core._BoundedFileSource(storage, path, 1)
        source.close()

        # When: the source is reopened
        # Then: the closed lifetime refuses
        with pytest.raises(OptimizerError, match="source is closed"):
            source.open_source()
        storage.release()

    def should_refuse_open_when_shared_storage_was_discarded(self) -> None:
        # Given: an open logical source whose backing stage is explicitly discarded
        storage = stage_core._StageStorage()
        path = storage.root / "member"
        path.write_bytes(b"x")
        source = stage_core._BoundedFileSource(storage, path, 1)
        storage.discard()

        # When: the source tries to reopen its removed file
        # Then: storage state refuses before filesystem access
        with pytest.raises(OptimizerError, match="source is closed"):
            source.open_source()
        source.close()


class WhenTheClosedStageSetLifecycleIsMisused:
    @pytest.mark.parametrize(
        ("member", "bound"),
        (
            pytest.param(cast(OptimizerArtifactMember, "foreign"), 1, id="member"),
            pytest.param("descriptor", True, id="boolean-bound"),
            pytest.param("descriptor", 0, id="zero-bound"),
            pytest.param("descriptor", 1 << 64, id="above-u64-bound"),
        ),
    )
    def should_refuse_a_foreign_member_or_bound(
        self, member: OptimizerArtifactMember, bound: int
    ) -> None:
        # Given: a fresh stage and one invalid member-opening input
        stage = stage_core.RunnerOptimizerArtifactStageSet()

        # When: the member is opened
        # Then: invalid roster or arithmetic input refuses
        with pytest.raises(OptimizerError, match=r"cannot be opened|bound must be"):
            stage.open_member(member, bound)
        stage.abort()

    def should_refuse_duplicate_member_open(self) -> None:
        # Given: one already-open descriptor member
        stage = stage_core.RunnerOptimizerArtifactStageSet()
        sink = stage.open_member("descriptor", 4)

        # When: the same member is opened again
        # Then: duplicate staging refuses
        with pytest.raises(OptimizerError, match="cannot be opened"):
            stage.open_member("descriptor", 4)
        sink.close()
        stage.abort()

    def should_refuse_seal_before_member_close(self) -> None:
        # Given: one descriptor member that remains open
        stage = stage_core.RunnerOptimizerArtifactStageSet()
        sink = stage.open_member("descriptor", 4)

        # When: its digest is sealed
        # Then: the unclosed member refuses
        with pytest.raises(OptimizerError, match="closed and nonempty"):
            stage.seal("descriptor")
        sink.close()
        stage.abort()

    def should_refuse_seal_of_an_empty_member(self) -> None:
        # Given: one closed descriptor member with no payload
        stage = stage_core.RunnerOptimizerArtifactStageSet()
        sink = stage.open_member("descriptor", 4)
        sink.close()

        # When: its digest is sealed
        # Then: the empty member refuses
        with pytest.raises(OptimizerError, match="closed and nonempty"):
            stage.seal("descriptor")
        stage.abort()

    def should_refuse_seal_of_an_unopened_member(self) -> None:
        # Given: a fresh stage with no descriptor member
        stage = stage_core.RunnerOptimizerArtifactStageSet()

        # When: the unopened member is sealed
        # Then: the missing member refuses
        with pytest.raises(OptimizerError, match="cannot be sealed"):
            stage.seal("descriptor")
        stage.abort()

    def should_refuse_repeated_member_seal(self) -> None:
        # Given: a stage whose descriptor member is already sealed
        stage = stage_core.RunnerOptimizerArtifactStageSet()
        _sealed_member(stage)

        # When: the same member is sealed again
        # Then: the repeated transition refuses
        with pytest.raises(OptimizerError, match="cannot be sealed"):
            stage.seal("descriptor")
        stage.abort()

    def should_refuse_member_seal_after_abort(self) -> None:
        # Given: an aborted stage
        stage = stage_core.RunnerOptimizerArtifactStageSet()
        stage.abort()

        # When: a member is sealed after termination
        # Then: the terminal transition refuses
        with pytest.raises(OptimizerError, match="cannot be sealed"):
            stage.seal("descriptor")

    def should_refuse_repeated_stage_completion(self) -> None:
        # Given: one fully completed stage
        stage = _complete_stage()

        # When: completion is requested again
        # Then: the repeated transition refuses
        with pytest.raises(OptimizerError, match="cannot complete twice"):
            stage.complete()

    def should_make_abort_idempotent(self) -> None:
        # Given: one stage that has already been aborted
        stage = stage_core.RunnerOptimizerArtifactStageSet()
        stage.abort()
        terminal_state = (
            stage._aborted,
            stage._completed,
            stage._storage.discarded,
            tuple(stage._members),
        )

        # When: abort is requested again
        stage.abort()

        # Then: every observable terminal field remains unchanged
        assert (
            (
                stage._aborted,
                stage._completed,
                stage._storage.discarded,
                tuple(stage._members),
            )
            == terminal_state
            == (True, False, True, ())
        )

    def should_delegate_destructor_cleanup_to_failure_suppression(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: one live stage observed through the destructor helper
        observed: list[object] = []
        live = stage_core.RunnerOptimizerArtifactStageSet()
        monkeypatch.setattr(
            stage_core,
            "_suppress_cleanup_failures",
            observed.append,
        )

        # When: the live stage's destructor path executes
        live.__del__()

        # Then: exactly its abort action is delegated to suppression
        assert observed == [live.abort]
        live.abort()
