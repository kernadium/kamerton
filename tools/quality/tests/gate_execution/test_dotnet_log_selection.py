"""Each direct coverage command must retain its exact project-specific logger."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from kamerton_quality.coverage_execution.coverage_command_policy import coverlet_arguments


@pytest.mark.parametrize(
    "mutation",
    [
        pytest.param("unchanged", id="registered-logger"),
        pytest.param("missing", id="logger-absent"),
        pytest.param("moved", id="logger-out-of-position"),
        pytest.param("duplicate", id="logger-repeated"),
        pytest.param("wrong-file", id="logger-path-mismatch"),
    ],
)
def test_should_require_the_exact_logger_when_matching_registered_projects(
    mutation: str,
) -> None:
    # Given: the five coverage rows, with their ordinary project's matching test options.
    root = Path(__file__).resolve().parents[4]
    decision = json.loads((root / "spec/decisions/COV-001.json").read_bytes())
    rows = decision["execution"]["dotnet_coverlet_merge_commands"]["commands"]
    assert [row["id"] for row in rows] == [
        "dotnet_coverlet_data_types_json",
        "dotnet_coverlet_educational_json",
        "dotnet_coverlet_optimized_json",
        "dotnet_coverlet_random_number_generation_json",
        "dotnet_coverlet_tensorpack_json",
    ]
    for row in rows:
        covered = list(row["argv"])
        # When: the log argument is absent, in another position, doubled or for another file.
        index = covered.index("-nodeReuse:false") + 1
        if mutation == "missing":
            covered.pop(index)
        elif mutation == "moved":
            covered.append(covered.pop(index))
        elif mutation == "duplicate":
            covered.insert(index, covered[index])
        elif mutation == "wrong-file":
            covered[index] = covered[index].replace(row["id"], "different_command")
        # Then: only the unchanged row names the registered command, and none permits reuse.
        assert (tuple(covered[3:]) == coverlet_arguments(row["id"], covered[2])) == (
            mutation == "unchanged"
        )
        assert covered[:2] == ["dotnet", "msbuild"]
        assert not any(
            approved["coverage_command_id"] == row["id"]
            for approved in decision["execution"]["test_reuse"]["approved_duplicate_commands"]
        )
