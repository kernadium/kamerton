"""Context separation and strict fresh release behavior at existing entrypoint seams."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest
from kamerton_quality import gate_registry
from kamerton_quality.coverage_evidence import coverage_raw_reuse
from kamerton_quality.coverage_execution import coverage_environment
from kamerton_quality.coverage_julia import coverage_julia_input
from kamerton_quality.coverage_part_data import python_parts, records
from kamerton_quality.development.development_runtime import RuntimeIdentity
from kamerton_quality.language_verification import reporting

from tools.quality.tests.coverage_evidence.test_coverage_part_reuse import source_repository
from tools.quality.tests.native_toolchains.fixture_host_support import (
    fixture_executable,
    fixture_git,
)

__all__ = ["source_repository"]

_RUNTIME = RuntimeIdentity("sha256:" + "1" * 64, {"python": "observed"}, "kernel", "driver")


def _install_collector_contexts(
    monkeypatch: pytest.MonkeyPatch,
    resolver: Callable[[coverage_raw_reuse.CoveragePart], RuntimeIdentity],
) -> tuple[
    tuple[coverage_raw_reuse.CoveragePart, coverage_raw_reuse.CoveragePart],
    list[str],
]:
    first = coverage_raw_reuse.CoveragePart("python", {}, {}, (), {}, {}, "", (), {})
    second = replace(first, part_id="tooling")
    observed: list[str] = []

    def context(part: coverage_raw_reuse.CoveragePart) -> RuntimeIdentity:
        observed.append(part.part_id)
        return resolver(part)

    monkeypatch.setattr(records, "source_proof", context)
    return (first, second), observed


def test_should_refuse_union_when_collectors_have_different_original_runtimes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: Two independent producers have different authenticated runtime observations.
    parts, observed = _install_collector_contexts(
        monkeypatch,
        lambda part: (
            _RUNTIME if part.part_id == "python" else replace(_RUNTIME, gpu_driver="changed")
        ),
    )
    # When: Composition checks their original contexts before reading measured hits.
    with pytest.raises(ValueError, match=r"^independent Python collector runtime contexts differ$"):
        python_parts.require_matching_context(parts)
    # Then: Both producer contexts were inspected before the exact mismatch refused composition.
    assert observed == ["python", "tooling"]


def test_should_allow_union_when_both_original_contexts_are_equal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: Equal authenticated runtime contexts from two genuine independent collectors.
    parts, observed = _install_collector_contexts(monkeypatch, lambda _part: _RUNTIME)
    # When: The composition context guard checks both original producers.
    python_parts.require_matching_context(parts)
    # Then: Both contexts were validated, rather than trusting only the first collector.
    assert observed == ["python", "tooling"]


def test_should_remove_outer_claims_when_ordinary_fixture_environment_is_built(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: Valid orchestration claims that ordinary fixture tests must not inherit.
    names = ("KAMERTON_SOURCE_COMMIT", "KAMERTON_SOURCE_TREE", "KAMERTON_SOURCE_BINDING_REFERENCE")
    for name in names:
        monkeypatch.setenv(name, "outer-claim")
    # When: Existing ordinary gate policy creates its child environment.
    child = gate_registry._gate_environment()
    # Then: Fixture-owned identities remain independent; no broad PATH expansion is introduced.
    assert not set(names) & child.keys()
    assert (
        child["PYTHONPATH"]
        == "canonical-reference/src:canonical-reference:tools/quality/src:tools/test-harness/src"
    )


def test_should_bind_current_checkout_when_native_julia_coverage_has_no_source_exports(
    monkeypatch: pytest.MonkeyPatch,
    source_repository: Path,
) -> None:
    # Given: Coverage starts in a clean checkout with Git available but no identity exports.
    runner = {"PATH": str(fixture_executable().parent)}
    source = {
        "KAMERTON_SOURCE_COMMIT": fixture_git(source_repository, "rev-parse", "HEAD"),
        "KAMERTON_SOURCE_TREE": fixture_git(source_repository, "rev-parse", "HEAD^{tree}"),
    }
    seen: list[object] = []

    def overlay(closed: object, runner: object) -> tuple[Path, dict[str, str]]:
        seen.append((closed, runner))
        return Path("/observed/julia"), dict(source)

    monkeypatch.setattr(coverage_environment, "julia_native_child", overlay)
    # When: The covered Julia host is prepared using the same boundary as full coverage.
    _host, child = coverage_julia_input._julia_environment(
        source_repository, {}, True, runner_environment=runner
    )
    # Then: Native source identity is retained without leaking it into ordinary test fixtures.
    assert seen == [({}, {**runner, **source})]
    assert child == source


def test_should_report_only_actual_row_costs_when_duplicate_tests_execute_again(
    tmp_path: Path,
) -> None:
    # Given: Existing row observations, including a dependency-blocked duplicate without timing.
    log = tmp_path / "ordinary.jsonl"
    rows = [
        {
            "component_id": "dotnet_educational",
            "gate_id": "test",
            "command_index": 0,
            "observed_exit": 0,
            "elapsed_seconds": 1.25,
            "reuse_refused": "RegistryError: coverage test reuse observation is missing",
        },
        {
            "component_id": "dotnet_educational",
            "gate_id": "test",
            "command_index": 1,
            "status": "unavailable",
        },
    ]
    log.write_text("\n".join(json.dumps(row) for row in rows))
    decision = {
        "execution": {
            "test_reuse": {
                "approved_duplicate_commands": [
                    {"component_id": "dotnet_educational", "test_command_index": index}
                    for index in (0, 1)
                ]
            }
        }
    }
    # When: The language report projects the existing timed rows, without launching a benchmark.
    costs = reporting.duplicate_costs(log, decision)
    # Then: Only measured execution contributes time; missing timing is not fabricated as PASS/zero.
    assert costs["elapsed_seconds"] == rows[0]["elapsed_seconds"]
    assert costs["rows"] == rows
    assert costs["timing_complete"] is False
    assert costs["reuse_refused"] == [
        {
            "component_id": "dotnet_educational",
            "command_index": 0,
            "reason": "RegistryError: coverage test reuse observation is missing",
        }
    ]
