"""Join the admitted ordinary request prefix to the unchanged session work cap."""

from __future__ import annotations

import os
from pathlib import PurePosixPath

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    open_parent_at,
    require_array,
    require_object,
    require_string,
    sha256_bytes,
    validate_relative_path,
)
from ..measurement.measurement_inference_inputs import (
    INFERENCE_CONTROL_ROLE,
    MAXIMUM_FORWARD_COUNT,
    inference_control,
)
from ..runtime.source_binding import SOURCE_BINDING_ARTIFACT_PATH, bound_source_environment
from ..storage.completion_bytes import read_captured_file
from ..time_budget.train_sequence_inputs import (
    TRAIN_SEQUENCE_CONTROL_ROLE,
    cyclic_train_pair_count,
    train_sequence_control,
)

_SHARED_TRAIN_INPUTS = 6
_INPUTS_PER_UPDATE = 2


def session_environment(
    work_fd: int, request: JsonObject, source_binding: JsonObject
) -> dict[str, str]:
    reference = require_object(request["source_binding_reference"], "source binding reference")
    environment = bound_source_environment(
        dict(os.environ),
        source_binding,
        source_binding_reference=reference,
    )
    source_file = read_captured_file(
        SOURCE_BINDING_ARTIFACT_PATH, work_fd, SOURCE_BINDING_ARTIFACT_PATH
    )
    if reference["byte_count"] != len(source_file.payload) or reference["sha256"] != sha256_bytes(
        source_file.payload
    ):
        raise BenchmarkError(
            "BENCH_ENGINE_SOURCE", "warm source binding artifact changed before launch"
        )
    return environment


def _require_cyclic_train_work(work_fd: int, rows: list[JsonObject], work: int) -> None:
    by_name = {require_string(row["name"], "input role"): row for row in rows}
    pair_count = cyclic_train_pair_count(by_name)
    reference = by_name[TRAIN_SEQUENCE_CONTROL_ROLE]
    relative = validate_relative_path(
        require_string(reference["path"], "train control"), "train control"
    )
    parent, leaf = open_parent_at(work_fd, PurePosixPath(relative).parts, create=False)
    try:
        captured = read_captured_file(relative, parent, leaf)
        expected = train_sequence_control(work, cycle_length=pair_count)
        if (
            captured.payload != expected
            or reference["sha256"] != sha256_bytes(captured.payload)
            or reference["byte_count"] != str(len(captured.payload))
        ):
            raise BenchmarkError(
                "BENCH_SESSION_WORK", "session work differs from authenticated train step count"
            )
    finally:
        os.close(parent)


def require_session_request_work(
    work_fd: int, request: JsonObject, work: int, *, maximum: int = MAXIMUM_FORWARD_COUNT
) -> None:
    rows = [
        require_object(value, "ordinary input")
        for value in require_array(request["inputs"], "inputs")
    ]
    names = [require_string(row["name"], "input role") for row in rows]
    if len(names) != len(set(names)):
        raise BenchmarkError("BENCH_SESSION_WORK", "duplicate ordinary input role")
    if request["verb"] == "train":
        if TRAIN_SEQUENCE_CONTROL_ROLE in names:
            _require_cyclic_train_work(work_fd, rows, work)
            return
        expected = {
            f"step_{ordinal:08d}_{role}" for ordinal in range(work) for role in ("input", "target")
        }
        if len(rows) != _SHARED_TRAIN_INPUTS + _INPUTS_PER_UPDATE * work or not expected.issubset(
            names
        ):
            raise BenchmarkError(
                "BENCH_SESSION_WORK", "session work differs from exact ordinary training prefix"
            )
        return
    controls = [row for row in rows if row["name"] == INFERENCE_CONTROL_ROLE]
    if len(controls) != 1:
        raise BenchmarkError(
            "BENCH_SESSION_WORK", "session forward prefix lacks its single control"
        )
    reference = controls[0]
    relative = validate_relative_path(
        require_string(reference["path"], "forward control"), "forward control"
    )
    parent, leaf = open_parent_at(work_fd, PurePosixPath(relative).parts, create=False)
    try:
        captured = read_captured_file(relative, parent, leaf)
        if (
            captured.payload != inference_control(work, maximum=maximum)
            or reference["sha256"] != sha256_bytes(captured.payload)
            or reference["byte_count"] != str(len(captured.payload))
        ):
            raise BenchmarkError(
                "BENCH_SESSION_WORK", "session work differs from authenticated forward count"
            )
    finally:
        os.close(parent)
