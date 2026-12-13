"""All dataset tests use tiny in-memory bytes; no test downloads or trains a network."""

import hashlib
import io
from pathlib import Path
from typing import BinaryIO

import pytest
from kamerton_benchmark.jsonio import BenchmarkError
from kamerton_benchmark.learning.dataset_download import DatasetFile, fetch_dataset_file


def test_should_reuse_verified_cache_when_a_second_download_is_requested(tmp_path: Path) -> None:
    # Given: one tiny pinned source and a recorder instead of a network transport.
    payload = b"dataset-fixture"
    specification = DatasetFile(
        "fixture.gz", len(payload), hashlib.sha256(payload).hexdigest(), (1,)
    )
    requested: list[str] = []

    def source(url: str) -> BinaryIO:
        requested.append(url)
        return io.BytesIO(payload)

    # When: the explicit command requests the same dataset twice.
    first = fetch_dataset_file(tmp_path, specification, opener=source)
    second = fetch_dataset_file(tmp_path, specification, opener=source)
    # Then: cached bytes are rechecked, without another download or any training.
    assert first["status"] == "downloaded"
    assert second["status"] == "cached"
    assert len(requested) == 1
    assert (tmp_path / specification.name).read_bytes() == payload
    assert not list(tmp_path.glob(".download-*"))


@pytest.mark.parametrize(
    "payload",
    (
        pytest.param(b"shor", id="truncated"),
        pytest.param(b"larger", id="over-extent"),
        pytest.param(b"bad!!", id="wrong-checksum"),
    ),
)
def test_should_refuse_download_when_retained_identity_does_not_match(
    tmp_path: Path,
    payload: bytes,
) -> None:
    # Given: a five-byte expected source with a different length or digest.
    specification = DatasetFile("fixture.gz", 5, hashlib.sha256(b"right").hexdigest(), (1,))
    # When: the download is admitted.
    # Then: no invalid final cache entry or scratch file survives admission.
    with pytest.raises(BenchmarkError) as caught:
        fetch_dataset_file(tmp_path, specification, opener=lambda _url: io.BytesIO(payload))
    assert caught.value.code == "BENCH_DATASET_IDENTITY"
    assert not list(tmp_path.iterdir())


def test_should_preserve_corrupt_cache_when_it_requires_user_attention(tmp_path: Path) -> None:
    # Given: pre-existing user bytes, which the downloader must never replace silently.
    path = tmp_path / "fixture.gz"
    path.write_bytes(b"wrong")
    specification = DatasetFile(path.name, 5, hashlib.sha256(b"right").hexdigest(), (1,))
    # When: a download is requested for that name.
    with pytest.raises(BenchmarkError, match="SHA-256 differs"):
        fetch_dataset_file(tmp_path, specification)
    # Then: the original bytes remain available for diagnosis.
    assert path.read_bytes() == b"wrong"
