"""Measured-launch tuning choice-source telemetry strictly scoped to scored receipts."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path, PurePosixPath

from ..jsonio import JsonObject, JsonValue, load_json

_ALLOWED_CHOICE_SOURCES = frozenset({"tuned", "default"})
_MIN_STORE_PATH_PARTS = 2


def _validated_store_path(
    raw_path: JsonValue, tuning_roots: frozenset[str], *, required: bool
) -> tuple[bool, str | None]:
    if raw_path is None:
        return (not required), None
    if (
        not isinstance(raw_path, str)
        or not raw_path
        or raw_path.startswith("/")
        or "\\" in raw_path
    ):
        return False, None
    parts = PurePosixPath(raw_path).parts
    if (
        len(parts) < _MIN_STORE_PATH_PARTS
        or any(part in {".", ".."} for part in parts)
        or parts[0] not in tuning_roots
    ):
        return False, None
    return True, PurePosixPath(*parts).as_posix()


def _parse_measured_launch_entry(
    item: JsonValue, *, sample_id: str, tuning_roots: frozenset[str]
) -> JsonObject | None:
    if not isinstance(item, dict):
        return None
    source = item.get("choice_source")
    launch_key = item.get("launch_key")
    if (
        not isinstance(source, str)
        or source not in _ALLOWED_CHOICE_SOURCES
        or not isinstance(launch_key, str)
        or not launch_key
    ):
        return None
    if "stage" in item and item["stage"] != "score":
        return None
    if "sample_id" in item and item["sample_id"] != sample_id:
        return None
    store_ok, normalized_path = _validated_store_path(
        item.get("store_path"), tuning_roots, required=(source == "tuned")
    )
    if not store_ok:
        return None
    entry: JsonObject = {"choice_source": source, "launch_key": launch_key}
    if normalized_path is not None:
        entry["store_path"] = normalized_path
    return entry


def _scored_sample_identity(observation: JsonValue) -> tuple[str, str] | None:
    if not isinstance(observation, dict):
        return None
    position = observation.get("position")
    sample = observation.get("sample")
    if (
        not isinstance(position, dict)
        or position.get("stage") != "score"
        or not isinstance(sample, dict)
        or sample.get("stage") != "score"
        or type(sample.get("duration_ns")) is not int
        or int(str(sample["duration_ns"])) < 1
    ):
        return None
    sample_id = sample.get("sample_id")
    request_id = sample.get("request_id")
    if (
        not isinstance(sample_id, str)
        or not sample_id
        or "/" in sample_id
        or "\\" in sample_id
        or sample_id in {".", ".."}
        or not isinstance(request_id, str)
        or not request_id.strip()
    ):
        return None
    return sample_id, request_id


def _measured_launch_choices_for_observation(
    bundle_path: Path, observation: JsonValue, tuning_roots: frozenset[str]
) -> list[JsonObject] | None:
    identity = _scored_sample_identity(observation)
    if identity is None:
        return None
    sample_id, expected_request_id = identity
    receipt_path = bundle_path / "samples" / sample_id / "outputs" / "report.json"
    if not receipt_path.is_file():
        return None
    receipt = load_json(
        receipt_path, "scored sample report", canonical=True, document_kind="report"
    )
    provenance = receipt.get("provenance")
    raw_choices = (
        provenance.get("measured_launch_choices") if isinstance(provenance, dict) else None
    )
    if (
        receipt.get("request_id") != expected_request_id
        or not isinstance(raw_choices, list)
        or not raw_choices
    ):
        return None
    parsed = [
        _parse_measured_launch_entry(item, sample_id=sample_id, tuning_roots=tuning_roots)
        for item in raw_choices
    ]
    return (
        None
        if any(entry is None for entry in parsed)
        else [entry for entry in parsed if entry is not None]
    )


def summarize_choice_source(
    bundle_path: Path, tuning_roots: Sequence[str], store_path: Path | None, *, xla: bool = False
) -> JsonObject:
    """Export per-launch choice_source and tuning_applied telemetry for measured scored launches.

    Reads only explicitly defined measured-launch receipts (samples/<score-sample>/outputs/
    report.json -> provenance.measured_launch_choices) bound to benchmark scored_observations
    with matching identity. Calibration, fill, diagnostic, unkeyed, or incomplete records are
    ignored and reported as choice_source='unknown' with tuning_applied=None.
    """
    del store_path, xla
    if not tuning_roots:
        return {"choice_source": "none", "tuning_applied": False, "launch_choice_sources": []}
    unknown: JsonObject = {
        "choice_source": "unknown",
        "tuning_applied": None,
        "launch_choice_sources": [],
    }
    report_path = bundle_path / "report.json"
    if not report_path.is_file():
        return unknown
    report = load_json(report_path, "cell report", canonical=True, document_kind="report")
    if report.get("report_kind") != "benchmark":
        return unknown
    scored = report.get("scored_observations")
    if not isinstance(scored, list) or not scored:
        return unknown
    root_set = frozenset(tuning_roots)
    launches: list[JsonObject] = []
    for observation in scored:
        obs_choices = _measured_launch_choices_for_observation(bundle_path, observation, root_set)
        if obs_choices is None:
            return unknown
        launches.extend(obs_choices)
    distinct = {str(item["choice_source"]) for item in launches}
    summary_source = next(iter(distinct)) if len(distinct) == 1 else "mixed"
    tuning_applied = "tuned" in distinct
    return {
        "choice_source": summary_source,
        "tuning_applied": tuning_applied,
        "launch_choice_sources": list(launches),
    }


__all__ = ["summarize_choice_source"]
