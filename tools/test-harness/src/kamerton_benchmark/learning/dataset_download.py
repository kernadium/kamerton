"""Optional, checksum-verified Fashion-MNIST cache. No import or build downloads data."""

import hashlib
import os
import tempfile
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Protocol, cast

from ..jsonio import BenchmarkError, JsonObject

SOURCE_TITLE = "Zalando Research Fashion-MNIST"
SOURCE_URL = "https://github.com/zalandoresearch/fashion-mnist"
SOURCE_REVISION = "b2617bb6d3ffa2e429640350f613e3291e10b141"
RETRIEVED_DATE = "2026-11-09"
_SOURCE_ROOT = (
    "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/"
    + SOURCE_REVISION
    + "/data/fashion/"
)
_CHUNK_BYTES = 1 << 20


@dataclass(frozen=True, slots=True)
class DatasetFile:
    name: str
    byte_count: int
    sha256: str
    shape: tuple[int, ...]

    def __post_init__(self) -> None:
        if Path(self.name).name != self.name or self.name in {"", ".", ".."}:
            raise ValueError("dataset filename must be one relative component")


# Retained identity: exact official gzip bytes at SOURCE_REVISION, retrieved on RETRIEVED_DATE.
# Each SHA-256 was computed from the bytes and cross-checked against the official README MD5.
FILES = (
    DatasetFile(
        "train-images-idx3-ubyte.gz",
        26421880,
        "3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84",
        (60000, 28, 28),
    ),
    DatasetFile(
        "train-labels-idx1-ubyte.gz",
        29515,
        "a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1a3aa29af54cc90845",
        (60000,),
    ),
    DatasetFile(
        "t10k-images-idx3-ubyte.gz",
        4422102,
        "346e55b948d973a97e58d2351dde16a484bd415d4595297633bb08f03db6a073",
        (10000, 28, 28),
    ),
    DatasetFile(
        "t10k-labels-idx1-ubyte.gz",
        5148,
        "67da17c76eaffca5446c3361aaab5c3cd6d1c2608764d35dfb1850b086bf8dd5",
        (10000,),
    ),
)


def _safe_cache(cache: Path) -> None:
    if not cache.is_absolute() or any(path.is_symlink() for path in (cache, *cache.parents)):
        raise BenchmarkError(
            "BENCH_DATASET_CACHE", "dataset cache must be absolute without symlinks"
        )
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)


def verify_dataset_file(path: Path, specification: DatasetFile) -> bytes:
    """Refuse changed, truncated, redirected or corrupted cached data before decoding."""
    if path.is_symlink() or not path.is_file() or path.stat().st_size != specification.byte_count:
        raise BenchmarkError(
            "BENCH_DATASET_IDENTITY", "dataset file is missing or has wrong extent"
        )
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(descriptor, "rb") as stream:
        payload = stream.read(specification.byte_count + 1)
    digest = hashlib.sha256(payload).hexdigest()
    if len(payload) != specification.byte_count:
        raise BenchmarkError("BENCH_DATASET_IDENTITY", "dataset extent changed while reading")
    if digest != specification.sha256:
        raise BenchmarkError("BENCH_DATASET_IDENTITY", "dataset SHA-256 differs")
    return payload


def fetch_dataset_file(
    cache: Path,
    specification: DatasetFile,
    *,
    opener: Callable[[str], BinaryIO] | None = None,
) -> JsonObject:
    """Fetch once into private scratch, verify, then create the final cache entry atomically."""
    _safe_cache(cache)
    destination = cache / specification.name
    if destination.exists() or destination.is_symlink():
        verify_dataset_file(destination, specification)
        return {"name": specification.name, "status": "cached", "sha256": specification.sha256}
    url = _SOURCE_ROOT + specification.name
    open_source = opener or _open_source
    with tempfile.NamedTemporaryFile(dir=cache, prefix=".download-", delete=False) as temporary:
        scratch = Path(temporary.name)
        try:
            with open_source(url) as source:
                _copy_bounded(source, temporary, specification.byte_count)
            temporary.flush()
            os.fsync(temporary.fileno())
            verify_dataset_file(scratch, specification)
            try:
                os.link(scratch, destination, follow_symlinks=False)
            except FileExistsError:
                verify_dataset_file(destination, specification)
        finally:
            scratch.unlink(missing_ok=True)
    return {"name": specification.name, "status": "downloaded", "sha256": specification.sha256}


def _open_source(url: str) -> BinaryIO:
    return cast(BinaryIO, urllib.request.urlopen(url, timeout=30))


class _Writable(Protocol):
    def write(self, payload: bytes) -> int: ...


def _copy_bounded(source: BinaryIO, destination: _Writable, expected_bytes: int) -> None:
    count = 0
    while chunk := source.read(_CHUNK_BYTES):
        count += len(chunk)
        if count > expected_bytes:
            raise BenchmarkError("BENCH_DATASET_IDENTITY", "download exceeds the pinned extent")
        destination.write(chunk)
    if count != expected_bytes:
        raise BenchmarkError("BENCH_DATASET_IDENTITY", "download is truncated")


def download_fashion_mnist(cache: Path) -> JsonObject:
    """An explicit user action, separate from training, evaluation and offline tests."""
    return {
        "schema": "kamerton.dataset-cache/v1",
        "title": SOURCE_TITLE,
        "source_url": SOURCE_URL,
        "source_revision": SOURCE_REVISION,
        "retrieved_date": RETRIEVED_DATE,
        "files": [fetch_dataset_file(cache, specification) for specification in FILES],
        "training_executed": False,
    }
