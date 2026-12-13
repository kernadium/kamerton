"""The language entrypoint reuses existing executors without erasing independent verdicts."""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
from kamerton_quality import cli
from kamerton_quality.coverage_evidence import coverage_raw_reuse
from kamerton_quality.coverage_execution import coverage_execution, coverage_execution_dependencies
from kamerton_quality.development.development_runtime import RuntimeIdentity
from kamerton_quality.gate_registry import (
    QualityComponent,
    SourceBudgets,
    load_quality_components,
)
from kamerton_quality.language_verification import (
    capture,
    judgment,
    model,
    results,
    session,
    state,
    workflow,
)
from kamerton_smoke.input_ownership import input_consumers

_ROOT = Path(__file__).parents[4]

_RUNTIME = RuntimeIdentity("sha256:" + "1" * 64, {"python": "actual-fixture"}, "kernel", "driver")


def _component(identifier: str) -> QualityComponent:
    return QualityComponent(
        identifier,
        "interpreted",
        Path(identifier),
        {"test": (("test",),)},
        SourceBudgets(450, 80, 300, 10),
    )


def test_should_separate_shared_tooling_when_languages_are_grouped() -> None:
    # Given: Registered Python engine/canonical, tooling, docs_site and native components.
    components = tuple(
        _component(name)
        for name in (
            "benchmark_tui",
            "docs_site",
            "python_triton",
            "quality_tools",
            "canonical_reference",
            "smoke_harness",
            "rust_burn",
        )
    )
    # When: The entrypoint derives a finite grouping, without another argv registry.
    languages = model.languages(components)
    # Then: Tooling and docs_site are independent and every current component appears once.
    assert [row.language_id for row in languages] == [
        "rust",
        "python",
        "shared_python_tooling",
        "docs_site",
    ]
    assert languages[1].component_ids == {"canonical_reference", "python_triton"}
    assert languages[2].component_ids == {"benchmark_tui", "quality_tools", "smoke_harness"}
    assert languages[3].component_ids == {"docs_site"}
    assert languages[3].part_id is None


def test_should_continue_collection_when_an_independent_ordinary_check_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: A synthetic ordinary launcher failure, with independent coverage still runnable.
    language = model.Language("rust", (_component("rust_burn"),))
    current = session.Session(
        cast(coverage_execution._RunState, SimpleNamespace(root=tmp_path)),
        _RUNTIME,
        {},
        (),
        tmp_path,
        (),
    )
    seen: list[str] = []

    def ordinary(
        _root: Path,
        _language: model.Language,
        _comparison: str,
        output: Path,
        _covered: object = None,
    ) -> tuple[bool, str]:
        output.write_text("{}\n")
        return False, "ordinary failure"

    monkeypatch.setattr(capture, "run_ordinary", ordinary)
    monkeypatch.setattr(session, "require_unchanged", lambda *_args: _RUNTIME)

    def collect(*_args: object, **_kwargs: object) -> tuple[None, tuple[str, ...]]:
        seen.append("coverage")
        return None, ("covered failure",)

    monkeypatch.setattr(capture, "run_part", collect)
    # When: The existing ordinary result is followed by the owning coverage unit.
    observed = workflow._collect(language, current, "base")
    # Then: Both distinct failures remain visible; neither is synthesized as unavailable/PASS.
    assert seen == ["coverage"]
    assert observed.errors == ("ordinary failure", "covered failure")
    assert not observed.ordinary_passed


def test_should_keep_python_independent_when_its_own_collector_already_passes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: One complete Python unit and an independently failed tooling unit.
    part = coverage_raw_reuse.CoveragePart("python", {}, {}, (), {}, {}, "", (), {})
    language = model.Language("python", (_component("python_triton"),))
    row = results.Collected(language, tmp_path, True, part, (), _RUNTIME)
    monkeypatch.setattr(judgment, "judge_language", lambda *_args, **_kwargs: {"status": "passed"})
    # When: The owning floor judge already succeeds without tooling executions.
    selected = results.judged_parts(tmp_path, row, {}, {})
    # Then: The retained pass has no incidental failed-tooling dependency.
    assert selected == (part,)


@pytest.mark.parametrize(
    "failed",
    (
        pytest.param(False, id="missing-own-collector"),
        pytest.param(True, id="failed-own-collector"),
    ),
)
def test_should_refuse_borrowed_pass_when_the_owning_collector_is_not_successful(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failed: bool,
) -> None:
    # Given: Tooling observations cannot substitute for missing/failed Python execution.
    language = model.Language("python", (_component("python_triton"),))
    tooling = coverage_raw_reuse.CoveragePart("tooling", {}, {}, (), {}, {}, "", (), {})
    row = results.Collected(language, tmp_path, True, None, ("failed",) if failed else (), _RUNTIME)
    monkeypatch.setattr(
        judgment, "judge_language", lambda *_args: pytest.fail("missing owner was judged")
    )
    # When: A complementary successful producer exists but the mandatory own unit does not.
    with pytest.raises(ValueError, match="owning language collector"):
        results.judged_parts(tmp_path, row, {"tooling": tooling}, {})
    # Then: No complete per-language pass is invented from another language's collector.
    assert row.part is None


@pytest.mark.parametrize(
    "content",
    (
        pytest.param("not JSON", id="malformed-json"),
        pytest.param('{"language_passes": []}', id="invalid-pass-table"),
    ),
)
def test_should_run_fresh_when_plain_language_state_is_invalid(
    tmp_path: Path, content: str
) -> None:
    # Given: A regular state file that carries no authentic eligible language pass.
    path = tmp_path / "state.json"
    path.write_text(content)
    language = model.Language("python", (_component("python_triton"),))
    # When: The reader and selector refuse the candidate rather than accepting a status label.
    kept, reasons = state.select_passes(tmp_path, (language,), state.load_state(path), _RUNTIME)
    # Then: Current verification runs afresh; malformed state is never a synthetic PASS.
    assert not kept
    assert set(reasons) == {"python"}


@pytest.mark.parametrize(
    "saved", (pytest.param(True, id="saved-passes"), pytest.param(False, id="no-pass-storage"))
)
def test_should_route_development_landings_when_the_existing_cli_is_used(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, saved: bool
) -> None:
    # Given: The existing development CLI and one shared language/input selector.
    calls: list[object] = []

    def record(*args: object, **_kwargs: object) -> int:
        calls.append(args)
        return 0

    monkeypatch.setattr(workflow, "run", record)
    args = argparse.Namespace(
        repository_root=tmp_path,
        development=True,
        comparison_ref="base",
        development_state=Path("build/state.json") if saved else None,
        development_output=Path("build/attempt"),
    )
    # When: The established check --development route is invoked.
    result = cli._run_check(args)
    # Then: It does not call the uninstrumented-only landing executor.
    assert result == 0
    assert calls == [
        (
            tmp_path,
            "base",
            tmp_path / "build/state.json" if saved else None,
            tmp_path / "build/attempt",
        )
    ]


def test_should_keep_registered_coverage_argv_when_python_tooling_is_separated(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Given: One declared parallel-mode collector family.
    commands = tuple(
        {"id": name, "argv": [name]}
        for name in (
            "python_coverage_erase",
            "python_coverage_run",
            "python_canonical_suite_coverage_combine",
            "python_canonical_suite_coverage_json",
            "python_harness_coverage_run",
            "python_quality_coverage_run",
            "python_coverage_combine",
            "python_coverage_json",
        )
    )
    monkeypatch.setattr(
        coverage_execution_dependencies, "registered_commands", lambda _root: commands
    )
    # When: Independent development units select existing registered rows.
    python = coverage_execution_dependencies.registered_part_commands(tmp_path, "python")
    tooling = coverage_execution_dependencies.registered_part_commands(tmp_path, "tooling")
    # Then: Logical argv stay exact; tooling tests are not Python-language prerequisites.
    assert all(row in commands for row in (*python, *tooling))
    assert "python_quality_coverage_run" not in {row["id"] for row in python}
    assert {row["id"] for row in tooling} == {
        "python_coverage_erase",
        "python_harness_coverage_run",
        "python_quality_coverage_run",
        "python_coverage_combine",
        "python_coverage_json",
    }


def test_should_have_a_complete_independent_gate_set_when_the_tui_is_registered() -> None:
    # Given: the actual registered components, not a copied expected command list.
    components = load_quality_components(_ROOT / "spec/quality-gates.json", _ROOT)

    # When: the TUI's own entry is selected.
    matching = [row for row in components if row.component_id == "benchmark_tui"]

    # Then: it has the common interpreted gates and belongs to shared tooling, not an engine.
    assert len(matching) == 1
    assert matching[0].path == Path("tools/benchmark-tui")
    assert set(matching[0].gates) == {"format", "lint", "typecheck", "test", "duplication"}
    assert model.language_for(matching[0]) == "shared_python_tooling"


@pytest.mark.parametrize(
    "instrumented",
    [pytest.param(False, id="ordinary"), pytest.param(True, id="instrumented")],
)
def test_should_select_the_client_and_its_checks_when_only_tui_implementation_changes(
    instrumented: bool,
) -> None:
    # Given: all real component owners and one file used only by the protocol client.
    components = load_quality_components(_ROOT / "spec/quality-gates.json", _ROOT)
    source = "tools/benchmark-tui/src/kamerton_benchmark_tui/launcher.py"

    # When: the existing conservative map resolves its declared consumers.
    owners = input_consumers(source, components, instrumented=instrumented)

    # Then: no engine consumes the optional viewer, and no viewer check disappears.
    assert owners == {"benchmark_tui", "quality_tools"}


def test_should_keep_unknown_tool_paths_global_when_they_have_no_declared_consumers() -> None:
    # Given: the same registered component census and an unknown tools path.
    components = load_quality_components(_ROOT / "spec/quality-gates.json", _ROOT)

    # When: a path outside the one new client prefix is selected.
    owners = input_consumers("tools/unknown-client/new.py", components)

    # Then: the conservative fallback is unchanged for every existing or unknown path.
    assert owners == {row.component_id for row in components}
