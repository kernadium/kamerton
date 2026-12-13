"""Independent collector observations keep exact source, statement and branch identities."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import pytest
from kamerton_quality.coverage_core.coverage_gate import CoverageError
from kamerton_quality.coverage_core.coverage_source import CensusFile
from kamerton_quality.coverage_part_data.python_observations import merge_observations

# The fixture is measured in its own process. A second measurement started and stopped
# inside the measured test process stops the outer sys.monitoring run from recording new
# lines in code it had already started measuring, so the suite's coverage would depend on
# test order.
_INHERITED_COVERAGE_SETTINGS = frozenset(
    {"COVERAGE_FILE", "COVERAGE_PROCESS_START", "COVERAGE_RCFILE"}
)


def _collect(root: Path, selected: bool) -> tuple[dict[str, Any], dict[str, str], CensusFile]:
    source = root / "source.py"
    source.write_text("def choose(flag):\n    if flag:\n        return 1\n    return 2\n")
    (root / "driver.py").write_text(f"from source import choose\n\nchoose({selected})\n")
    settings = root / "fixture.coveragerc"
    settings.write_text("[run]\nbranch = true\n")
    label = "positive" if selected else "negative"
    data, output = root / f"{label}.coverage", root / f"{label}.json"
    environment = {
        name: value
        for name, value in os.environ.items()
        if name not in _INHERITED_COVERAGE_SETTINGS
    }
    for arguments in (
        ("run", f"--rcfile={settings}", f"--data-file={data}", f"--include={source}", "driver.py"),
        ("json", f"--rcfile={settings}", f"--data-file={data}", "-o", str(output)),
    ):
        subprocess.run(
            (sys.executable, "-m", "coverage", *arguments),
            cwd=root,
            env=environment,
            check=True,
            capture_output=True,
            timeout=120,
        )
    raw = json.loads(output.read_text())
    raw["files"] = {"source.py": next(iter(raw["files"].values()))}
    content = source.read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    return raw, {"source.py": digest}, CensusFile("source.py", len(content), digest, "shared")


def test_should_union_observed_units_when_independent_collectors_overlap(tmp_path: Path) -> None:
    # Given: Real branch-capable reports with overlapping imports and opposite decisions.
    first, hashes, source = _collect(tmp_path, True)
    second, _hashes, _source = _collect(tmp_path, False)
    # When: The reports and a repeated producer are composed by identity.
    merged = merge_observations(
        tmp_path, ((first, hashes), (second, hashes), (first, hashes)), (source,), ()
    )
    # Then: The unchanged four-statement/two-branch denominator is counted once.
    row = cast(Mapping[str, Mapping[str, Any]], merged["files"])["source.py"]
    assert row["executed_lines"] == [1, 2, 3, 4]
    assert row["missing_lines"] == []
    assert (
        row["summary"]["covered_branches"]
        == row["summary"]["num_branches"]
        == len(row["executed_branches"])
    )
    assert row["summary"]["num_statements"] == len(row["executed_lines"])


@pytest.mark.parametrize(
    "damage",
    (
        pytest.param("source", id="changed-source"),
        pytest.param("missing", id="missing-collector"),
        pytest.param("summary", id="forged-counts"),
        pytest.param("duplicate", id="duplicate-line"),
        pytest.param("branch", id="omitted-branch"),
    ),
)
def test_should_refuse_composition_when_observation_identity_is_invalid(
    tmp_path: Path, damage: str
) -> None:
    # Given: A genuine report whose selected identity or denominator is then damaged.
    raw, hashes, source = _collect(tmp_path, True)
    if damage == "source":
        hashes["source.py"] = "0" * 64
    row = raw["files"]["source.py"]
    if damage == "summary":
        row["summary"]["covered_lines"] += 1
    if damage == "duplicate":
        row["executed_lines"].append(row["executed_lines"][0])
    if damage == "branch":
        row["missing_branches"] = []
    reports = () if damage == "missing" else ((raw, hashes),)
    before = copy.deepcopy(reports)
    expected = {
        "source": "COV001_MISSING_SOURCE_REPORT: no current observation: source.py",
        "missing": "COV001_MISSING_SOURCE_REPORT: Python part source census is empty",
        "summary": "COV001_INVALID_INPUT: Python observation denominator or counts differ",
        "duplicate": "COV001_INVALID_INPUT: Python observed lines are duplicated",
        "branch": "COV001_INVALID_INPUT: Python observation denominator or counts differ",
    }
    # When: Composition authenticates every source/line/branch rather than trusting totals.
    with pytest.raises(CoverageError, match="^" + re.escape(expected[damage]) + "$"):
        merge_observations(tmp_path, reports, (source,), ())
    # Then: The precise refusal preserves the original damaged evidence instead of repairing it.
    assert reports == before
