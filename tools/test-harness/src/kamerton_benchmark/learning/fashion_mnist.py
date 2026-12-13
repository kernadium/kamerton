"""Bounded IDX decoding and explicit pixel conversion for Zalando Research Fashion-MNIST.

Source: https://github.com/zalandoresearch/fashion-mnist (revision
b2617bb6d3ffa2e429640350f613e3291e10b141, retrieved 2026-11-09), License: MIT.
Pinned gzip SHA-256 checksums (also verified in ``dataset_download.FILES``):
- train-images-idx3-ubyte.gz: 3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84
- train-labels-idx1-ubyte.gz: a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1a3aa29af54cc90845
- t10k-images-idx3-ubyte.gz:  346e55b948d973a97e58d2351dde16a484bd415d4595297633bb08f03db6a073
- t10k-labels-idx1-ubyte.gz:  67da17c76eaffca5446c3361aaab5c3cd6d1c2608764d35dfb1850b086bf8dd5
"""

import gzip
import io
import math
import struct
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from ..jsonio import BenchmarkError
from .dataset_download import FILES, verify_dataset_file

_UNSIGNED_BYTE_CODE = 8  # IDX format type identifier, not an execution dtype.
_PIXEL_MAXIMUM = 255  # The full unsigned-byte intensity range; no image augmentation.
_CLASS_COUNT = 10


def read_idx(path: Path, expected_shape: tuple[int, ...]) -> NDArray[np.uint8]:
    """Decode only the exact expected unsigned-byte shape, with a bounded decompressor."""
    extent = math.prod(expected_shape)
    header_size = 4 + 4 * len(expected_shape)
    with gzip.open(path, "rb") as stream:
        raw = stream.read(header_size + extent + 1)
    return _idx_values(raw, expected_shape)


def _idx_values(raw: bytes, expected_shape: tuple[int, ...]) -> NDArray[np.uint8]:
    extent = math.prod(expected_shape)
    header_size = 4 + 4 * len(expected_shape)
    expected_header = struct.pack(
        ">HBB" + "I" * len(expected_shape),
        0,
        _UNSIGNED_BYTE_CODE,
        len(expected_shape),
        *expected_shape,
    )
    if raw[:header_size] != expected_header or len(raw) != header_size + extent:
        raise BenchmarkError("BENCH_DATASET_IDX", "IDX header, shape or payload extent differs")
    return np.frombuffer(raw, dtype=np.uint8, offset=header_size).reshape(expected_shape)


def load_split(cache: Path, split: str) -> tuple[NDArray[np.float32], NDArray[np.uint32]]:
    """Read an already downloaded split; never contact the network on a missing cache."""
    if split not in {"train", "test"}:
        raise BenchmarkError("BENCH_DATASET_SPLIT", "dataset split must be train or test")
    start = 0 if split == "train" else 2
    image_file, label_file = FILES[start : start + 2]
    values = []
    for specification in (image_file, label_file):
        compressed = verify_dataset_file(cache / specification.name, specification)
        maximum = 4 + 4 * len(specification.shape) + math.prod(specification.shape)
        with gzip.GzipFile(fileobj=io.BytesIO(compressed)) as stream:
            raw = stream.read(maximum + 1)
        values.append(_idx_values(raw, specification.shape))
    images, labels = values
    if images.shape[0] != labels.shape[0] or bool(np.any(labels >= _CLASS_COUNT)):
        raise BenchmarkError("BENCH_DATASET_LABEL", "labels do not match the image/class inventory")
    inputs = images.reshape(images.shape[0], -1).astype(np.float32) / np.float32(_PIXEL_MAXIMUM)
    return inputs, labels.astype(np.uint32)
