"""What a benchmark version is made of, recorded in one manifest and checked against the tree.

The benchmark has its own version, separate from the code's (the root VERSION file). It covers
the networks, the numerics rules, the stored answers and the way engines are timed. The manifest
benchmarks/benchmark-definition.json records, for the current benchmark version:
- each defining decision (graph, numerics, measurement, scenarios, tolerance, random numbers)
  with its revision and the SHA-256 of its file;
- the SHA-256 of every network profile, of every training profile, of every timing plan and of
  the session settings;
- the stored answers: the SHA-256 of the suite manifest, which authenticates the suite's answers
  through their digests; the SHA-256 of the tolerance calibration registry, which declares the
  calibration's own stored answers by digest and the calibrated tolerances that judge every
  engine's result; and the SHA-256 of the answers package users download (null until the
  package is published).

The check fails when any recorded value differs from the tree while the version stays the same.
A deliberate change is then re-recorded with `--write` and reviewed, or the version moves on.

Usage: python -m kamerton_benchmark.definition --repository-root ROOT (--check | --write)
[--package-sha256 SHA256]
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

DEFINITION = Path("benchmarks/benchmark-definition.json")
SCHEMA = "kamerton.benchmark-definition/v1"
_DECISIONS = ("GRAPH-001", "NUMERICS-001", "MEAS-001", "SCEN-001", "TOL-001", "PRNG-001")
NETWORK_PROFILE_GLOB = "network-*.json"
_PROFILES = f"benchmarks/profiles/{NETWORK_PROFILE_GLOB}"
_TRAINING_PROFILES = "benchmarks/profiles/training-*.json"
_PLANS = "benchmarks/plans/*.json"
_SETTINGS = "benchmarks/forward-session-settings.json"
_ANSWERS_LOCATOR = Path("spec/canonical-reference-status.json")
_TOLERANCE_CALIBRATION = Path("spec/assets/tolerance/calibration.json")
_GROUPS = ("decisions", "network_profiles", "training_profiles", "timing_plans")
_EXIT_DIFFERENT = 1


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _files(root: Path, pattern: str) -> list[dict[str, str]]:
    return [
        {"path": path.relative_to(root).as_posix(), "sha256": _sha256(path)}
        for path in sorted(root.glob(pattern))
    ]


def _decision(root: Path, decision_id: str) -> dict[str, object]:
    path = root / "spec/decisions" / f"{decision_id}.json"
    revision = json.loads(path.read_bytes())["revision"]
    return {"decision_id": decision_id, "revision": revision, "sha256": _sha256(path)}


def current_definition(
    root: Path, benchmark_version: str, package_sha256: str | None
) -> dict[str, object]:
    """The definition the tree holds now, for the given version and answers package."""
    locator = json.loads((root / _ANSWERS_LOCATOR).read_bytes())
    return {
        "schema": SCHEMA,
        "benchmark_version": benchmark_version,
        "decisions": [_decision(root, decision_id) for decision_id in _DECISIONS],
        "network_profiles": _files(root, _PROFILES),
        "training_profiles": _files(root, _TRAINING_PROFILES),
        "timing_plans": [*_files(root, _PLANS), *_files(root, _SETTINGS)],
        "stored_answers": {
            "suite_manifest_sha256": locator["suite_manifest"]["sha256"],
            "tolerance_calibration_sha256": _sha256(root / _TOLERANCE_CALIBRATION),
            "package_sha256": package_sha256,
        },
    }


def recorded_definition(root: Path) -> dict[str, object]:
    document = json.loads((root / DEFINITION).read_bytes())
    if not isinstance(document, dict) or document.get("schema") != SCHEMA:
        raise ValueError(f"{DEFINITION} is not a {SCHEMA} document")
    return document


def _package(recorded: dict[str, object]) -> str | None:
    answers = recorded["stored_answers"]
    package = answers.get("package_sha256") if isinstance(answers, dict) else None
    return package if isinstance(package, str) else None


def differences(root: Path) -> list[str]:
    """Each recorded value that the tree no longer holds, one line each; empty when unchanged."""
    recorded = recorded_definition(root)
    current = current_definition(root, str(recorded["benchmark_version"]), _package(recorded))
    lines: list[str] = []
    for group in _GROUPS:
        before = {json.dumps(row, sort_keys=True) for row in _rows(recorded, group)}
        after = {json.dumps(row, sort_keys=True) for row in _rows(current, group)}
        lines.extend(f"{group}: recorded {row}, not in the tree" for row in sorted(before - after))
        lines.extend(f"{group}: in the tree {row}, not recorded" for row in sorted(after - before))
    answers_recorded, answers_now = recorded["stored_answers"], current["stored_answers"]
    if answers_recorded != answers_now:
        lines.append(f"stored_answers: recorded {answers_recorded}, in the tree {answers_now}")
    return lines


def _rows(document: dict[str, object], group: str) -> list[object]:
    rows = document.get(group)
    return rows if isinstance(rows, list) else []


def write_definition(root: Path, package_sha256: str | None = None) -> None:
    """Re-record the tree's values under the recorded version; the answers package keeps its
    recorded checksum unless a new one is given."""
    recorded = recorded_definition(root)
    package = package_sha256 if package_sha256 is not None else _package(recorded)
    current = current_definition(root, str(recorded["benchmark_version"]), package)
    text = json.dumps(current, indent=2) + "\n"
    (root / DEFINITION).write_text(text, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repository-root", type=Path, default=Path.cwd())
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="fail when the tree differs")
    mode.add_argument("--write", action="store_true", help="re-record the tree's values")
    parser.add_argument(
        "--package-sha256", help="with --write: the SHA-256 of the published answers package"
    )
    arguments = parser.parse_args(argv)
    root = arguments.repository_root.resolve()
    if arguments.write:
        write_definition(root, arguments.package_sha256)
        return 0
    lines = differences(root)
    for line in lines:
        print(line)
    return _EXIT_DIFFERENT if lines else 0


if __name__ == "__main__":
    raise SystemExit(main())
