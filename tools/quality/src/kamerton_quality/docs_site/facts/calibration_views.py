"""Calibration registry and TOL-001 scenario views for the documentation builder."""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

from .json_readers import load_json_object, require_object, require_string

_CALIBRATION_SCENARIOS = (
    ("1a", "Forward and backward pass, mean squared error, output bias", 2),
    ("1b", "Forward and backward pass, cross-entropy, no output bias", 2),
    ("1-adv", "As 1b on deliberately hostile inputs, plus one optimizer step", 2),
    ("2a", "Four training steps with AdamW, mean squared error, no output bias", 3),
    ("2b", "Four training steps with AdamW, cross-entropy, output bias", 2),
    ("3", "Four training steps with 8-bit optimizer state, cross-entropy, output bias", 2),
)


def _read_canonical_dtype(raw_row: dict[str, object], context: str) -> str:
    canonical = require_object(raw_row, "canonical", context)
    return require_string(canonical, "dtype", f"{context} canonical")


def _format_scenario_list(scenarios: list[str]) -> str:
    if not scenarios:
        return "none"
    if len(scenarios) == 1:
        return scenarios[0]
    return ", ".join(scenarios[:-1]) + " and " + scenarios[-1]


def _selector_layout(scope: dict[str, object]) -> tuple[int, int, int]:
    raw_fields = scope.get("selector_fields")
    if (
        not isinstance(raw_fields, list)
        or not all(isinstance(part, str) and part.strip() for part in raw_fields)
        or len(set(raw_fields)) != len(raw_fields)
        or "roster_id" not in raw_fields
        or "numeric_mode" not in raw_fields
    ):
        raise ValueError("TOL-001.json scope lacks valid selector_fields")
    return len(raw_fields), raw_fields.index("roster_id"), raw_fields.index("numeric_mode")


def _parse_identity_tuple(
    raw_identity: object, expected_length: int, context: str
) -> tuple[str, ...]:
    if (
        not isinstance(raw_identity, list)
        or len(raw_identity) != expected_length
        or not all(isinstance(part, str) and part.strip() for part in raw_identity)
    ):
        raise ValueError(f"{context} lacks a valid {expected_length}-part identity")
    return tuple(raw_identity)


def _parse_tol_inventory(
    scope: dict[str, object],
    field: str,
    expected_modes: frozenset[str],
    identity_length: int,
    mode_index: int,
) -> set[tuple[str, ...]]:
    raw_items = scope.get(field)
    if not isinstance(raw_items, list):
        raise ValueError(f"TOL-001.json scope lacks {field} list")
    identities: set[tuple[str, ...]] = set()
    for raw_item in raw_items:
        identity = _parse_identity_tuple(raw_item, identity_length, "TOL-001.json " + field)
        mode = identity[mode_index]
        if mode not in expected_modes:
            raise ValueError(f"TOL-001.json {field} has unexpected numeric mode: {mode}")
        if identity in identities:
            raise ValueError(f"TOL-001.json {field} repeats identity: " + "/".join(identity))
        identities.add(identity)
    return identities


def _record_bf16_row(
    raw_row: dict[str, object],
    scenario: str,
    control_screen_met: bool,
    by_scenario: dict[str, Counter[str]],
    totals: Counter[str],
) -> None:
    by_scenario[scenario]["total"] += 1
    totals["total"] += 1
    if not control_screen_met:
        by_scenario[scenario]["not_met"] += 1
        totals["not_met"] += 1
        return
    dtype = _read_canonical_dtype(raw_row, "met calibration row")
    if dtype not in {"bf16", "fp32"}:
        raise ValueError("unexpected calibration canonical dtype: " + dtype)
    by_scenario[scenario]["met"] += 1
    by_scenario[scenario][dtype] += 1
    totals["met"] += 1
    totals[dtype] += 1


def _tally_calibration_rows(
    raw_rows: list[object],
    identity_length: int,
    scenario_index: int,
    mode_index: int,
) -> tuple[dict[str, Counter[str]], Counter[str], int, set[tuple[str, ...]]]:
    by_scenario: dict[str, Counter[str]] = defaultdict(Counter)
    totals: Counter[str] = Counter()
    fp32_checked = 0
    seen_identities: set[tuple[str, ...]] = set()
    for raw_row in raw_rows:
        if not isinstance(raw_row, dict):
            raise ValueError("calibration row is not an object")
        identity = _parse_identity_tuple(
            raw_row.get("identity"), identity_length, "calibration row"
        )
        mode = identity[mode_index]
        if mode not in {"bf16", "fp32"}:
            raise ValueError("calibration row has unexpected numeric mode: " + mode)
        if identity in seen_identities:
            raise ValueError("calibration.json repeats row identity: " + "/".join(identity))
        seen_identities.add(identity)
        met = raw_row.get("control_screen_met")
        if not isinstance(met, bool):
            raise ValueError("calibration row lacks boolean control_screen_met")
        if mode == "bf16":
            _record_bf16_row(raw_row, identity[scenario_index], met, by_scenario, totals)
            continue
        if not met:
            raise ValueError("fp32 calibration row has unmet control screen: " + "/".join(identity))
        if _read_canonical_dtype(raw_row, "met fp32 calibration row") != "fp32":
            raise ValueError("unexpected fp32 calibration canonical dtype")
        fp32_checked += 1
    return by_scenario, totals, fp32_checked, seen_identities


def calibration_tokens(root: Path) -> dict[str, str]:
    """Derive scenario comparison counts and Markdown table from TOL-001 and calibration.json."""
    tol_document = load_json_object(root / "spec/decisions/TOL-001.json")
    normative = require_object(tol_document, "normative_value", "TOL-001.json")
    scope = require_object(normative, "scope", "TOL-001.json normative_value")
    identity_length, scenario_index, mode_index = _selector_layout(scope)
    calibration = load_json_object(root / "spec/assets/tolerance/calibration.json")
    raw_rows = calibration.get("rows")
    if not isinstance(raw_rows, list) or not raw_rows:
        raise ValueError("calibration.json has no rows")
    by_scenario, totals, fp32_checked, seen_identities = _tally_calibration_rows(
        raw_rows, identity_length, scenario_index, mode_index
    )
    expected_scenarios = {scenario for scenario, _, _ in _CALIBRATION_SCENARIOS}
    if set(by_scenario) != expected_scenarios:
        diff = ", ".join(sorted(set(by_scenario) ^ expected_scenarios))
        raise ValueError("calibration.json scenario set mismatch: " + diff)
    tol_calibrated = _parse_tol_inventory(
        scope, "calibrated_inventory", frozenset({"bf16", "fp32"}), identity_length, mode_index
    )
    if seen_identities != tol_calibrated:
        raise ValueError(
            "calibration.json row identities differ from TOL-001.json calibrated_inventory"
        )
    fp32_not_checked = _parse_tol_inventory(
        scope, "not_checked_inventory", frozenset({"fp32"}), identity_length, mode_index
    )
    if seen_identities & fp32_not_checked:
        raise ValueError("TOL-001.json calibrated_inventory overlaps not_checked_inventory")
    fp32_nc_by_scenario = Counter(item[scenario_index] for item in fp32_not_checked)
    scenario_order = [scenario for scenario, _, _ in _CALIBRATION_SCENARIOS]
    fully_checked_bf16 = [
        scenario for scenario in scenario_order if by_scenario[scenario]["not_met"] == 0
    ]
    unchecked_bf16 = [
        scenario for scenario in scenario_order if by_scenario[scenario]["not_met"] > 0
    ]
    fp32_nc_scenarios = [
        scenario for scenario in scenario_order if fp32_nc_by_scenario[scenario] > 0
    ]
    table_lines = [
        "| Scenario | What it runs | Blocks | BF16-mode comparisons | "
        "Checked (BF16 / FP32 stored) | Not checked |",
        "|---|---|---:|---:|---:|---:|",
        *(
            f"| {scenario} | {summary} | {blocks} | {by_scenario[scenario]['total']} | "
            f"{by_scenario[scenario]['met']} "
            f"({by_scenario[scenario]['bf16']} / {by_scenario[scenario]['fp32']}) | "
            f"{by_scenario[scenario]['not_met']} |"
            for scenario, summary, blocks in _CALIBRATION_SCENARIOS
        ),
    ]
    return {
        "calibration_scenario_table": "\n".join(table_lines),
        "calibration_total": str(totals["total"]),
        "calibration_met": str(totals["met"]),
        "calibration_met_bf16": str(totals["bf16"]),
        "calibration_met_fp32": str(totals["fp32"]),
        "calibration_not_met": str(totals["not_met"]),
        "calibration_1a_not_met": str(by_scenario["1a"]["not_met"]),
        "calibration_1_adv_not_met": str(by_scenario["1-adv"]["not_met"]),
        "calibration_fully_checked_bf16_scenarios": _format_scenario_list(fully_checked_bf16),
        "calibration_unchecked_bf16_scenarios": _format_scenario_list(unchecked_bf16),
        "fp32_checked_count": str(fp32_checked),
        "fp32_not_checked_count": str(len(fp32_not_checked)),
        "fp32_total_count": str(fp32_checked + len(fp32_not_checked)),
        "fp32_not_checked_scenarios": _format_scenario_list(fp32_nc_scenarios),
    }
