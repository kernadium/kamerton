"""Authenticate streamed trained master weights without materializing a second model."""

from __future__ import annotations

import os
from importlib import import_module
from io import BytesIO
from math import prod
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO

from ..jsonio import BenchmarkError, JsonObject, require_object, require_string
from ..storage.completion_bytes import (
    CapturedFile,
    admitted_shape_configuration,
    fp32_parameter_extent,
)

if TYPE_CHECKING:
    from kamerton_canonical.tensorpack import TensorDType


class _ExpectedMasterTensors:
    """The canonical reader checks the bytes and hash; this sink checks every named shape."""

    def __init__(self, shapes: dict[str, tuple[int, ...]]) -> None:
        self.remaining = shapes

    def open_record(
        self, *, name: str, dtype: TensorDType, shape: tuple[int, ...], payload_byte_count: int
    ) -> BinaryIO:
        if (
            dtype.name != "FP32"
            or self.remaining.pop(name, None) != shape
            or payload_byte_count != prod(shape) * dtype.byte_count
        ):
            raise BenchmarkError(
                "BENCH_TRAIN_ARTIFACT", "trained master name, shape or dtype differs"
            )
        return Path(os.devnull).open("wb")

    def commit(self) -> None:
        if self.remaining:
            raise BenchmarkError("BENCH_TRAIN_ARTIFACT", "trained master tensor is missing")

    def abort(self) -> None:
        self.remaining.clear()


def verify_trained_weight_layout(
    request: JsonObject, reference: JsonObject, file: CapturedFile
) -> None:
    model = admitted_shape_configuration(
        require_object(request["configuration"], "configuration")
    ).model_configuration
    extent, count, payload_bytes = fp32_parameter_extent(model)
    if reference["byte_count"] != str(extent):
        raise BenchmarkError(
            "BENCH_TRAIN_ARTIFACT", "trained weight pack differs from model extent"
        )
    configuration = import_module("kamerton_canonical.configuration")
    tensorpack = import_module("kamerton_canonical.tensorpack")
    layout = {
        item.name.canonical_name: item.shape.dimensions
        for item in configuration.plan_parameter_shapes(model)
    }
    try:
        with (
            BytesIO(file.payload)
            if file.streamed_descriptor is None
            else Path(f"/proc/self/fd/{file.streamed_descriptor}").open("rb")
        ) as source:
            tensorpack.read_tensorpack_to_staged_sink(
                source,
                _ExpectedMasterTensors(layout),
                expected_file_byte_count=extent,
                expected_sha256=require_string(reference["sha256"], "trained weight digest"),
                resource_budget=tensorpack.TensorPackResourceBudget(
                    maximum_file_byte_count=extent,
                    maximum_tensor_count=count,
                    maximum_total_payload_byte_count=payload_bytes,
                ),
            )
    except tensorpack.TensorPackFormatError as error:
        raise BenchmarkError(
            "BENCH_TRAIN_ARTIFACT", "trained master TensorPack is malformed"
        ) from error
