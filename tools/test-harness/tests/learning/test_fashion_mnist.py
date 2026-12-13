"""Small offline IDX fixtures exercise shape and decompression boundaries."""

import gzip
import struct
from pathlib import Path

import pytest
from kamerton_benchmark.jsonio import BenchmarkError
from kamerton_benchmark.learning.fashion_mnist import read_idx


@pytest.mark.parametrize(
    "mutation",
    (
        pytest.param("none", id="valid"),
        pytest.param("shape", id="wrong-shape"),
        pytest.param("type", id="wrong-type"),
        pytest.param("truncated", id="missing-pixel"),
        pytest.param("trailing", id="extra-pixel"),
    ),
)
def test_should_admit_only_expected_bytes_when_a_tiny_idx_image_is_decoded(
    tmp_path: Path,
    mutation: str,
) -> None:
    # Given: an independently encoded one-image, two-by-two unsigned-byte IDX object.
    shape = (2, 2, 2) if mutation == "shape" else (1, 2, 2)
    code = 9 if mutation == "type" else 8
    header = struct.pack(">HBBIII", 0, code, 3, *shape)
    pixels = bytes([0, 1, 254, 255])
    if mutation == "truncated":
        pixels = pixels[:-1]
    if mutation == "trailing":
        pixels += b"\x00"
    path = tmp_path / "tiny.gz"
    path.write_bytes(gzip.compress(header + pixels))
    # When: the exact decoder admits the expected image dimensions.
    if mutation == "none":
        result = read_idx(path, (1, 2, 2))
        # Then: every original byte is present, in its original row-major order.
        assert result.tobytes() == pixels
        assert result.shape == (1, 2, 2)
    else:
        # Adjacent malformed encodings are rejected, never reshaped or truncated.
        with pytest.raises(BenchmarkError, match="IDX header, shape or payload"):
            read_idx(path, (1, 2, 2))
