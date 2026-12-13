"""Given/When/Then contracts for TensorPack create-once publication refusals.

The codec publishes a verified stage by copying it into a same-directory private file, rereading
that copy against the stage digest and hard-linking it into place. These tests replace the
filesystem at the link and sync boundaries and assert the exact refusal and that no file remains.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import BinaryIO, Literal, NoReturn

import pytest

from kamerton_triton.tensorpack import TensorPackErrorCode, write_tensor_pack
from tests.tensorpack.tensorpack_refusal_test_support import BUDGET, RECORDS, refusal


class WhenATensorPackIsPublished:
    def should_refuse_a_destination_that_is_not_a_path(self) -> None:
        # Given: records and a destination that is not a path value
        destination = 7

        # When: they are published
        error = refusal(lambda: write_tensor_pack(RECORDS, destination, BUDGET))  # type: ignore[arg-type]  # negative control: a non-path destination

        # Then: the destination is refused before any file is created
        assert (error.code, str(error)) == (
            TensorPackErrorCode.INVALID_FORMAT,
            "TensorPack publication destination must be a filesystem path",
        )

    def should_refuse_a_destination_in_a_missing_directory(self, tmp_path: Path) -> None:
        # Given: a destination whose parent directory does not exist
        destination = tmp_path / "absent" / "state.tpk"

        # When: the records are published there
        error = refusal(lambda: write_tensor_pack(RECORDS, destination, BUDGET))

        # Then: the private publication stage cannot be created and nothing appears
        assert (error.code, str(error)) == (
            TensorPackErrorCode.STREAM_IO_FAILED,
            "TensorPack publication stage I/O failed",
        )
        assert tuple(tmp_path.iterdir()) == ()

    def should_leave_no_residue_when_the_filesystem_refuses_the_link(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a filesystem that refuses hard links into the destination directory
        destination = tmp_path / "state.tpk"
        refused_links: list[tuple[str, str]] = []

        def refuse_link(source: str, target: str) -> NoReturn:
            refused_links.append((Path(source).name, Path(target).name))
            raise PermissionError(1, "Operation not permitted")

        monkeypatch.setattr(os, "link", refuse_link)

        # When: the records are published there
        error = refusal(lambda: write_tensor_pack(RECORDS, destination, BUDGET))

        # Then: the create-once link failure is a stream failure and the private copy is removed
        assert (error.code, str(error)) == (
            TensorPackErrorCode.STREAM_IO_FAILED,
            "TensorPack create-once publication failed",
        )
        assert [target for _source, target in refused_links] == ["state.tpk"]
        assert refused_links[0][0].startswith(".state.tpk.tensorpack-")
        assert tuple(tmp_path.iterdir()) == ()

    def should_refuse_a_publication_copy_that_changes_before_its_reread(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a filesystem whose sync step corrupts the first byte of the private copy
        destination = tmp_path / "state.tpk"
        synchronize = os.fsync

        def corrupt_then_synchronize(descriptor: int) -> None:
            os.pwrite(descriptor, b"\xff", 0)
            synchronize(descriptor)

        monkeypatch.setattr(os, "fsync", corrupt_then_synchronize)

        # When: the records are published there
        error = refusal(lambda: write_tensor_pack(RECORDS, destination, BUDGET))

        # Then: the reread refuses the mutated copy before the link and nothing is left behind
        assert error.code is TensorPackErrorCode.INVALID_FORMAT
        assert tuple(tmp_path.iterdir()) == ()

    @pytest.mark.parametrize(
        "tamper_mode",
        [
            pytest.param("flip_byte", id="digest-mismatch"),
            pytest.param("append_byte", id="size-mismatch"),
        ],
    )
    def should_refuse_staged_file_when_bytes_or_size_mismatch_receipt_at_publish(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tamper_mode: str
    ) -> None:
        # Given: a staged file mutated after canonical reread succeeds, right before publication
        destination = tmp_path / "state.tpk"
        original_open = Path.open
        staged_read_opens = 0

        def tamper_on_publish_check(path: Path, mode: Literal["rb"] = "rb") -> BinaryIO:
            nonlocal staged_read_opens
            if mode == "rb" and path.name.startswith(".state.tpk.tensorpack-"):
                staged_read_opens += 1
                if staged_read_opens == 2:
                    with original_open(path, "rb") as staged:
                        data = bytearray(staged.read())
                    if tamper_mode == "flip_byte":
                        data[0] ^= 0xFF
                    else:
                        data.append(0x00)
                    with original_open(path, "wb") as staged:
                        staged.write(data)
            return original_open(path, mode)

        monkeypatch.setattr(Path, "open", tamper_on_publish_check)

        # When: write_tensor_pack attempts to link the mutated staged file against the receipt
        error = refusal(lambda: write_tensor_pack(RECORDS, destination, BUDGET))

        # Then: publish_create_once verifies staged bytes and size, refuses, and leaves no residue
        assert staged_read_opens == 2
        assert (error.code, str(error)) == (
            TensorPackErrorCode.INVALID_FORMAT,
            "TensorPack publication receipt is invalid",
        )
        assert tuple(tmp_path.iterdir()) == ()
