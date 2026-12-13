"""Minimal retained Python coverage evidence for the retention edge and replay tests."""

from __future__ import annotations

from pathlib import Path

from kamerton_quality.coverage_core.coverage_gate import canonical_json_bytes
from kamerton_quality.coverage_evidence import coverage_evidence as evidence

INPUT_SHA256 = "a" * 64


def raw_coverage() -> dict[str, object]:
    return {
        "files": {},
        "meta": {"branch_coverage": True, "timestamp": "now", "version": "7.18.0"},
    }


def coverage_report() -> dict[str, object]:
    return {
        "execution": {
            "self_verifying_command": {
                "argv": ["python", "verify"],
                "expected_exit": 0,
                "id": "coverage_verify",
                "observation_boundary": "outer coverage execute runner",
            }
        }
    }


def retention_request(root: Path, output_root: Path | None = None) -> evidence.RetentionRequest:
    return evidence.RetentionRequest(
        root,
        root / "raw.json",
        output_root or root / "build/coverage/results",
        INPUT_SHA256,
        {},
        (),
        (),
        root / "check.json",
        root / "mutation.json",
        root / "execution.json",
    )


def write_retained_evidence(directory: Path) -> None:
    directory.mkdir(parents=True)
    raw_path = directory / "python-coverage.json"
    report_path = directory / "coverage-report.json"
    raw_path.write_bytes(canonical_json_bytes(raw_coverage()))
    report_path.write_bytes(canonical_json_bytes(coverage_report()))
    evidence._write_sums(directory, (raw_path, report_path))
