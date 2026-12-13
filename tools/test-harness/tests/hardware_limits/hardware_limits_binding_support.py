"""Shared independent fixture projection for identical native probe settings."""

from typing import cast

from kamerton_benchmark.hardware_limits.schemas import JsonObject
from kamerton_benchmark.jsonio import JsonValue


def probe_measurement_fields(document: JsonObject) -> tuple[str, ...]:
    """Serialize the same native probe settings in both independent fixtures."""

    compute = cast(JsonObject, document["compute"])
    dimensions = cast(JsonObject, compute["dimensions"])
    compute_samples = cast(JsonObject, compute["raw_samples"])
    bandwidth = cast(JsonObject, document["memory_bandwidth"])
    bandwidth_samples = cast(JsonObject, bandwidth["raw_samples"])
    return (
        cast(str, dimensions["rows"]),
        cast(str, dimensions["columns"]),
        cast(str, dimensions["contraction"]),
        str(compute_samples["warmup_iterations"]),
        str(compute_samples["iterations_per_sample"]),
        str(len(cast(list[JsonValue], compute_samples["sample_durations_nanoseconds"]))),
        cast(str, bandwidth["buffer_bytes"]),
        str(bandwidth_samples["warmup_iterations"]),
        str(bandwidth_samples["iterations_per_sample"]),
        str(len(cast(list[JsonValue], bandwidth_samples["sample_durations_nanoseconds"]))),
        cast(str, compute["datatype"]),
        cast(str, compute["accumulation_datatype"]),
        cast(str, compute["output_datatype"]),
    )
