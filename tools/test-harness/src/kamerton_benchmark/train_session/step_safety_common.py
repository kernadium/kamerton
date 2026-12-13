"""Shared terminal-record and progression checks for training-session stop receipts."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    load_json,
    require_array,
    require_integer,
    require_object,
    require_string,
)
from ..storage.artifacts import file_record
from ..supervision.process_supervision import descendants_are_gone
from ..time_budget.duration_schedule import MAXIMUM_STARTS_PER_POINT

STOP_STAGES = frozenset({"calibration", "finish_reference", "score"})
TIMEOUT_TERMINAL_CODES = frozenset({"BENCH_SESSION_TIMEOUT"})
POINT_WALL_TERMINAL_CODES = frozenset(
    {"BENCH_POINT_WALL_LIMIT", "BENCH_SESSION_TIMEOUT", "BENCH_CANCELLED"}
)


@dataclass(frozen=True, slots=True)
class LiveTerminalPolicy:
    """Allowed terminal error codes and stages for a live session stop."""

    label: str
    allowed_codes: frozenset[str]
    allowed_stages: frozenset[str] = STOP_STAGES


def verify_live_terminal_cleanup(
    directory: Path,
    invocation: JsonObject,
    cause: BenchmarkError,
    policy: LiveTerminalPolicy,
) -> tuple[str, int, Path]:
    stage = require_string(invocation["stage"], "train session stage")
    terminal_path = directory / "session-terminal.json"
    if terminal_path.is_symlink():
        raise BenchmarkError(
            "BENCH_FILE_SYMLINK", f"{policy.label} terminal record must not be a symlink"
        ) from cause
    if not terminal_path.is_file():
        raise cause
    terminal = load_json(terminal_path, f"{policy.label} terminal record", canonical=True)
    if (
        terminal.get("kind") != "session_terminal"
        or terminal.get("code") not in policy.allowed_codes
        or terminal.get("status") != "failed"
    ):
        raise cause
    if not descendants_are_gone(
        terminal, allow_cancelled="BENCH_CANCELLED" in policy.allowed_codes
    ):
        raise BenchmarkError(
            "BENCH_DESCENDANT_CLEANUP",
            f"{policy.label} stop did not reap all engine processes; locks kept held and "
            "run ended; a person is needed",
        ) from cause
    if stage not in policy.allowed_stages:
        raise cause
    ordinal = require_integer(
        invocation["ordinal"], 0, MAXIMUM_STARTS_PER_POINT - 1, "train session ordinal"
    )
    return stage, ordinal, terminal_path


def verify_terminal_document(
    root: Path,
    stop: JsonObject,
    sample_id: str,
    *,
    label: str = "step_safety_stop",
    allowed_codes: frozenset[str] = TIMEOUT_TERMINAL_CODES,
) -> JsonObject:
    terminal_ref = require_object(stop["terminal_record"], f"{label}.terminal_record")
    expected_path = f"samples/{sample_id}/session-terminal.json"
    if terminal_ref.get("path") != expected_path:
        raise BenchmarkError("BENCH_SESSION_REPLAY", f"{label} terminal_record path differs")
    terminal_path = root / expected_path
    if (
        terminal_path.is_symlink()
        or not terminal_path.is_file()
        or file_record(root, terminal_path) != terminal_ref
    ):
        raise BenchmarkError("BENCH_SESSION_REPLAY", f"{label} terminal_record differs")
    terminal = load_json(terminal_path, f"{label} terminal record", canonical=True)
    if (
        terminal.get("kind") != "session_terminal"
        or terminal.get("code") not in allowed_codes
        or terminal.get("status") != "failed"
    ):
        raise BenchmarkError(
            "BENCH_SESSION_REPLAY", f"{label} terminal record is not a session timeout"
        )
    if not descendants_are_gone(terminal, allow_cancelled="BENCH_CANCELLED" in allowed_codes):
        raise BenchmarkError("BENCH_DESCENDANT_CLEANUP", f"{label} lacks joined descendant cleanup")
    return terminal


def verify_stop_progression(
    stage: str, ordinal: int, metadata: JsonObject, *, label: str = "step_safety_stop"
) -> None:
    intervals = require_array(metadata.get("intervals"), "train_session.intervals")
    calibration = metadata.get("calibration")
    finish_ref = metadata.get("finish_reference")
    valid = (
        (
            stage == "calibration"
            and ordinal == 0
            and calibration is None
            and finish_ref is None
            and not intervals
        )
        or (
            stage == "finish_reference"
            and ordinal == 0
            and calibration is not None
            and finish_ref is None
            and not intervals
        )
        or (stage == "score" and calibration is not None and ordinal == len(intervals))
    )
    if not valid:
        raise BenchmarkError(
            "BENCH_SESSION_REPLAY",
            f"{label} stage/ordinal contradicts train_session progression",
        )
