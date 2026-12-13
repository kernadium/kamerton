"""One in-memory staged TensorPack destination; engine tests retain their own producing paths."""

from __future__ import annotations

import hashlib
from io import BytesIO
from typing import BinaryIO

from kamerton_canonical.tensorpack import TensorPackWriteReceipt


class CaptureStage(BytesIO):
    """Capture private staged bytes when the writer closes its stream."""

    def __init__(self, capture: list[bytes]) -> None:
        super().__init__()
        self._capture = capture

    def close(self) -> None:
        if not self.closed:
            self._capture[:] = (self.getvalue(),)
        super().close()


class MemoryStagedSink:
    """Record staging, verification, publication, and cleanup observations."""

    def __init__(self, *, reject_publication: bool = False) -> None:
        self.reject_publication = reject_publication
        self.captured: list[bytes] = []
        self.published: bytes | None = None
        self.staging_open_count = 0
        self.publish_count = 0
        self.abort_count = 0

    def open_staging(self) -> BinaryIO:
        self.staging_open_count += 1
        return CaptureStage(self.captured)

    def open_staged_source(self) -> BinaryIO:
        return BytesIO(self.captured[0])

    def publish_create_once(self, receipt: TensorPackWriteReceipt) -> None:
        if self.reject_publication:
            raise RuntimeError("destination is already populated")
        assert receipt.file_byte_count == len(self.captured[0])
        assert receipt.sha256 == hashlib.sha256(self.captured[0]).hexdigest()
        assert self.published is None
        self.published = self.captured[0]
        self.publish_count += 1

    def abort(self) -> None:
        self.captured.clear()
        self.abort_count += 1


__all__ = ["MemoryStagedSink"]
