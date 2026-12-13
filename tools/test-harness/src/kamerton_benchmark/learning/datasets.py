"""Named learning dataset registry; stays engine-free and fail-closed."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from ..jsonio import BenchmarkError, JsonObject
from .dataset_download import download_fashion_mnist
from .fashion_mnist import load_split as load_fashion_mnist_split

DEFAULT_DATASET = "fashion_mnist"
DATASET_NAME_PATTERN = re.compile(r"^[a-z][a-z0-9_]*\Z", flags=re.ASCII)

type SplitLoader = Callable[[Path, str], tuple[NDArray[np.float32], NDArray[np.uint32]]]
type DatasetDownloader = Callable[[Path], JsonObject]


@dataclass(frozen=True, slots=True)
class DatasetAdapter:
    """Dataset-specific split decoder and explicit cache downloader."""

    name: str
    load_split: SplitLoader
    download: DatasetDownloader


REGISTERED_DATASETS: dict[str, DatasetAdapter] = {
    "fashion_mnist": DatasetAdapter(
        name="fashion_mnist",
        load_split=load_fashion_mnist_split,
        download=download_fashion_mnist,
    ),
}


def validate_dataset_name(name: str) -> str:
    """Admit only lowercase ASCII identifier names, refusing blank or path-like names."""
    if not isinstance(name, str) or DATASET_NAME_PATTERN.fullmatch(name) is None:
        raise BenchmarkError(
            "BENCH_LEARNING_DATASET",
            f"invalid learning dataset name {name!r}; expected lowercase ASCII identifier",
        )
    return name


def registered_dataset_names(
    registry: Mapping[str, DatasetAdapter] | None = None,
) -> tuple[str, ...]:
    """Return sorted registered dataset identifiers."""
    active = REGISTERED_DATASETS if registry is None else registry
    return tuple(sorted(active))


def resolve_dataset(
    name: str, *, registry: Mapping[str, DatasetAdapter] | None = None
) -> DatasetAdapter:
    """Resolve a named dataset adapter or fail closed with the available registry."""
    validated = validate_dataset_name(name)
    active = REGISTERED_DATASETS if registry is None else registry
    adapter = active.get(validated)
    if adapter is None:
        available = ", ".join(sorted(active)) or "<none>"
        raise BenchmarkError(
            "BENCH_LEARNING_DATASET",
            f"unknown learning dataset '{validated}'; registered datasets: {available}",
        )
    return adapter


def download_dataset(
    name: str, cache: Path, *, registry: Mapping[str, DatasetAdapter] | None = None
) -> JsonObject:
    """Explicitly fetch and verify a named learning dataset into cache."""
    return resolve_dataset(name, registry=registry).download(cache)


__all__ = [
    "DATASET_NAME_PATTERN",
    "DEFAULT_DATASET",
    "REGISTERED_DATASETS",
    "DatasetAdapter",
    "DatasetDownloader",
    "SplitLoader",
    "download_dataset",
    "registered_dataset_names",
    "resolve_dataset",
    "validate_dataset_name",
]
