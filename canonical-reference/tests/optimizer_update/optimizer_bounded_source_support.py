"""Tiny bounded-source test adapters for optimizer boundary tests."""

from contextlib import closing
from io import BytesIO
from typing import BinaryIO

from kamerton_canonical.optimizer.artifact_ports import OptimizerBoundedByteSource


class BytesSource:
    """Reopen a tiny immutable payload through the optimizer source port."""

    def __init__(self, payload: bytes) -> None:
        self._payload = payload

    @property
    def byte_count(self) -> int:
        return len(self._payload)

    def open_source(self) -> BinaryIO:
        return BytesIO(self._payload)

    def close(self) -> None:
        pass


def source_bytes(source: OptimizerBoundedByteSource) -> bytes:
    """Read a tiny test source completely."""

    with closing(source.open_source()) as stream:
        return stream.read()
