"""Closed private diagnostic inputs, not a successor public benchmark contract."""

from dataclasses import fields
from typing import cast

from ...jsonio import JsonObject, JsonValue, require_integer, require_object, require_string
from ..errors import ConfigurationError
from ..semantic_types import MAXIMUM_UNSIGNED_64
from .diagnostic import PointContext
from .model_types import (
    FloatFormat,
    GraphShape,
    MatrixFormat,
    OptimizerKind,
    StorageWidths,
    TrainingFormats,
)


def _closed(document: JsonObject, names: set[str]) -> JsonObject:
    if set(document) != names:
        raise ConfigurationError(
            f"private diagnostic input fields differ: {sorted(set(document) ^ names)}"
        )
    return document


def _boolean(value: JsonValue) -> bool:
    if type(value) is not bool:
        raise ConfigurationError("private diagnostic Boolean must not be an integer alias")
    return value


def _matrix(value: JsonValue) -> MatrixFormat:
    document = _closed(
        require_object(value, "actual matrix formats"), {"operand", "accumulation", "output"}
    )
    if document["accumulation"] != "fp32":
        raise ConfigurationError("no implemented diagnostic probe for non-FP32 accumulation")
    return MatrixFormat(
        cast(FloatFormat, require_string(document["operand"], "operand format")),
        "fp32",
        cast(FloatFormat, require_string(document["output"], "output format")),
    )


def _shape(value: JsonValue) -> GraphShape:
    document = _closed(
        require_object(value, "GRAPH-001 shape"), {field.name for field in fields(GraphShape)}
    )
    dimensions = {
        name: require_integer(document[name], 1, MAXIMUM_UNSIGNED_64, name)
        for name in document
        if name != "output_bias"
    }
    return GraphShape(
        dimensions["input_width"],
        dimensions["model_width"],
        dimensions["intermediate_width"],
        dimensions["block_count"],
        dimensions["output_width"],
        dimensions["batch_size"],
        _boolean(document["output_bias"]),
    )


def _formats(value: JsonValue) -> TrainingFormats:
    document = _closed(
        require_object(value, "physical format declaration"),
        {field.name for field in fields(TrainingFormats)},
    )
    storage = _closed(
        require_object(document["storage"], "physical role byte widths"),
        {field.name for field in fields(StorageWidths)},
    )
    widths = StorageWidths(
        **{
            name: require_integer(value, 1, MAXIMUM_UNSIGNED_64, name)
            for name, value in storage.items()
        }
    )
    return TrainingFormats(
        _matrix(document["forward"]),
        _matrix(document["input_gradient"]),
        _matrix(document["weight_gradient"]),
        widths,
        cast(OptimizerKind, require_string(document["optimizer"], "optimizer")),
        _boolean(document["refresh_compute_parameters"]),
    )


def parse_model_input(document: JsonObject) -> tuple[GraphShape, TrainingFormats, PointContext]:
    """A caller-owned point projection remains explicitly external to public evidence."""
    _closed(document, {"shape", "formats", "point", "measurement_basis"})
    if document["measurement_basis"] != "ordinary_train_session_completed_work_v1":
        raise ConfigurationError(
            "whole-training work requires ordinary_train_session_completed_work_v1"
        )
    point = _closed(
        require_object(document["point"], "observed point"),
        {field.name for field in fields(PointContext)},
    )
    seconds = point["observed_step_seconds"]
    if type(seconds) not in {int, float}:
        raise ConfigurationError("observed step seconds must be an actual numeric value")
    return (
        _shape(document["shape"]),
        _formats(document["formats"]),
        PointContext(
            require_string(point["machine_toolchain_power_sha256"], "point context SHA-256"),
            require_string(point["provider"], "actual matrix provider"),
            cast(int | float, seconds),
        ),
    )
