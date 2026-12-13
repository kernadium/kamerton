"""Closed declarations/context; no public engine setting or override channel."""

from __future__ import annotations

from ..jsonio import (
    MAXIMUM_JSON_ARRAY_ITEMS,
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    require_array,
    require_exact_fields,
    require_integer,
    require_object,
)
from ..measurement.measurement_inference_inputs import MAXIMUM_FORWARD_COUNT
from ..supervision.session_evidence import SESSION_EVIDENCE_FILES
from .tuning_budget import wall_budget_basis
from .tuning_statistics import MINIMUM_PILOT_BLOCKS, MINIMUM_SCORED_BLOCKS

TUNING_MODE = "tuning_v1"
MAXIMUM_PILOT_BLOCKS = 16
ARM_MEMORY_RUN_COUNT = 2
# One retained reference per invocation, including calibration, pilot and post-score memory.
MAXIMUM_SCORED_BLOCKS = (
    MAXIMUM_JSON_ARRAY_ITEMS - 2 - MAXIMUM_PILOT_BLOCKS * 4 - ARM_MEMORY_RUN_COUNT
) // 4
MAXIMUM_HISTORY = 64
_DECLARATION_FIELDS = frozenset(
    {
        "mode",
        "purpose",
        "baseline_selection",
        "fixed_work_count",
        "pilot_block_count",
        "minimum_scored_blocks",
        "wall_budget_seconds",
        "one_step_check",
        "selection_history",
        "transport",
        "warmup",
    }
)
_CONTEXT_FIELDS = frozenset(
    {
        "mode",
        "declaration",
        "stage",
        "ordinal",
        "label",
        "deadline_ns",
        "memory_work_count",
        "warm_work_count",
        "supplemental_run",
    }
)


def validate_tuning_declaration(value: JsonValue, maximum_work: int) -> JsonObject:
    """Targets are fixed by234; callers declare work/caps before the unscored pilot."""
    result = require_object(value, "tuning declaration")
    fields = _DECLARATION_FIELDS | (
        {"wall_budget_basis"} if "wall_budget_basis" in result else set()
    )
    require_exact_fields(result, frozenset(fields), "tuning declaration")
    if result["mode"] != TUNING_MODE or result["purpose"] not in {"before", "screen", "confirm"}:
        raise BenchmarkError("BENCH_TUNING_DECLARATION", "unknown internal tuning purpose/mode")
    if result["baseline_selection"] not in {"frozen_before", "current_best"}:
        raise BenchmarkError("BENCH_TUNING_DECLARATION", "baseline must be an explicit fresh arm")
    if (
        result["purpose"] in {"before", "confirm"}
        and result["baseline_selection"] != "frozen_before"
    ):
        raise BenchmarkError(
            "BENCH_TUNING_DECLARATION", "before/final confirmation uses frozen before"
        )
    require_integer(result["fixed_work_count"], 1, maximum_work, "fixed ordinary work")
    _validate_transport(result, maximum_work)
    require_integer(
        result["pilot_block_count"], MINIMUM_PILOT_BLOCKS, MAXIMUM_PILOT_BLOCKS, "pilot blocks"
    )
    require_integer(
        result["minimum_scored_blocks"],
        MINIMUM_SCORED_BLOCKS,
        MAXIMUM_SCORED_BLOCKS,
        "minimum scored blocks",
    )
    wall_budget_basis(result)
    if type(result["one_step_check"]) is not bool:
        raise BenchmarkError("BENCH_TUNING_DECLARATION", "one-step check must be boolean")
    history = require_array(result["selection_history"], "selection history")
    if result["purpose"] != "before" and not history:
        raise BenchmarkError(
            "BENCH_TUNING_HISTORY", "tuning must retain its measured before and selection history"
        )
    if len(history) > MAXIMUM_HISTORY or (result["purpose"] == "before" and history):
        raise BenchmarkError("BENCH_TUNING_HISTORY", "invalid bounded before/selection history")
    for reference in history:
        require_exact_fields(
            require_object(reference, "prior comparison"),
            frozenset({"path", "byte_count", "sha256"}),
            "prior comparison",
        )
    return result


def tuning_context(value: JsonObject | None) -> JsonObject | None:
    """Only comparison-owned context selects this collector, never environment or engine fields."""
    if value is None or value.get("mode") != TUNING_MODE:
        return None
    require_exact_fields(value, _CONTEXT_FIELDS, "tuning invocation context")
    if value["stage"] not in {"warm_calibration", "pilot", "score", "arm_memory"} or value[
        "label"
    ] not in {
        "baseline",
        "change",
    }:
        raise BenchmarkError("BENCH_TUNING_CONTEXT", "unknown tuning stage/arm")
    require_integer(value["ordinal"], 0, (1 << 53) - 1, "comparison ordinal")
    require_integer(value["deadline_ns"], 1, (1 << 63) - 1, "comparison deadline")
    declaration = require_object(value["declaration"], "comparison declaration")
    config = require_object(declaration["tuning"], "tuning declaration")
    validate_tuning_declaration(config, MAXIMUM_FORWARD_COUNT)
    if config["mode"] != TUNING_MODE:
        raise BenchmarkError("BENCH_TUNING_CONTEXT", "context changed its declared procedure")
    count = context_total_work(value)
    require_integer(value["warm_work_count"], 0, (1 << 53) - 1, "frozen common warm work")
    memory = require_integer(value["memory_work_count"], 1, count, "untimed memory work")
    first_check = (
        config["one_step_check"] is True
        and value["stage"] in {"warm_calibration", "pilot"}
        and value["ordinal"] in (0, 1)
    )
    if memory != (1 if first_check else count):
        raise BenchmarkError("BENCH_TUNING_CONTEXT", "untimed check count differs from declaration")
    purpose = value["supplemental_run"]
    if (
        (first_check and purpose != "one_step_check")
        or (not first_check and purpose not in {"deferred", "arm_peak_memory"})
        or (purpose == "arm_peak_memory") != (value["stage"] == "arm_memory")
    ):
        raise BenchmarkError("BENCH_TUNING_CONTEXT", "supplemental work purpose differs")
    return value


def context_work_count(value: JsonObject) -> int:
    config = require_object(
        require_object(value["declaration"], "comparison declaration")["tuning"],
        "tuning declaration",
    )
    return require_integer(config["fixed_work_count"], 1, (1 << 53) - 1, "fixed ordinary work")


def _validate_transport(config: JsonObject, maximum_work: int) -> None:
    if config["transport"] not in {"startup_inclusive", "ordinary_session"}:
        raise BenchmarkError("BENCH_TUNING_TRANSPORT", "unknown ordinary timing transport")
    if config["transport"] == "startup_inclusive":
        if config["warmup"] is not None:
            raise BenchmarkError(
                "BENCH_TUNING_TRANSPORT", "startup-inclusive timing has no warm session"
            )
        return
    warmup = require_object(config["warmup"], "ordinary session warmup")
    require_exact_fields(
        warmup, frozenset({"batch_work_count", "calibration_work_count"}), "warmup declaration"
    )
    batch = require_integer(warmup["batch_work_count"], 1, maximum_work, "warm batch count")
    total = require_integer(
        warmup["calibration_work_count"], batch, maximum_work, "full calibration prefix"
    )
    if total % batch:
        raise BenchmarkError(
            "BENCH_TUNING_WORK", "calibration prefix must be complete warm batches"
        )
    scored = require_integer(config["fixed_work_count"], 1, maximum_work, "scored work")
    if total + scored > maximum_work:
        raise BenchmarkError(
            "BENCH_TUNING_WORK", "warm plus scored work exceeds ordinary count cap"
        )


def context_total_work(value: JsonObject) -> int:
    config = require_object(
        require_object(value["declaration"], "comparison declaration")["tuning"],
        "tuning declaration",
    )
    if value["stage"] == "warm_calibration":
        return require_integer(
            require_object(config["warmup"], "warmup")["calibration_work_count"],
            1,
            (1 << 53) - 1,
            "full calibration prefix",
        )
    return context_work_count(value) + require_integer(
        value["warm_work_count"], 0, (1 << 53) - 1, "frozen common warm work"
    )


def tuning_protocol_budget(value: JsonObject) -> tuple[int, int]:
    """Existing hard evidence budget includes every retained frame and the source artifact."""
    declaration = require_object(value["declaration"], "declaration")
    config = require_object(declaration["tuning"], "tuning")
    if config["transport"] != "ordinary_session" or value["stage"] == "arm_memory":
        return 0, 0
    source = require_object(
        require_object(declaration["arms"], "arms")[str(value["label"])], "arm"
    )["source"]
    # READY, EMPTY, every RUN and FINISH share the session's fixed evidence files, whatever the
    # RUN count, plus source-binding.json, session-trace.json and session-completion.json.
    return SESSION_EVIDENCE_FILES + 3, len(canonical_json_bytes(source))
