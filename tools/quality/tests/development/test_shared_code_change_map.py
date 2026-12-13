"""Coarse shared-code change map and one-line selection explanations."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
from kamerton_build import changed_components
from kamerton_quality.coverage_execution import coverage_execution
from kamerton_quality.development import development_selection as selection
from kamerton_quality.development.development_runtime import RuntimeIdentity
from kamerton_quality.development.selection_explanation import (
    FALLBACK_ALL_FAMILIES,
    classify_path,
    format_selection_reason,
)
from kamerton_quality.gate_registry import (
    QualityComponent,
    load_json_object,
    validate_quality_registry,
)
from kamerton_quality.language_verification import (
    capture,
    model,
    refactoring,
    results,
    session,
    state,
    workflow,
)
from kamerton_smoke.input_ownership import input_consumers

from tools.quality.tests.native_toolchains.fixture_host_support import fixture_executable

_ROOT = Path(__file__).resolve().parents[4]
_BASELINE = "a" * 40
_RUNTIME = RuntimeIdentity(
    "sha256:" + "1" * 64,
    {"python": "observed-3.14"},
    "observed-host-kernel",
    "observed-amdgpu-driver",
)
_TOOLING = frozenset({"quality_tools", "smoke_harness"})


def _components() -> tuple[QualityComponent, ...]:
    return validate_quality_registry(_ROOT / "spec/quality-gates.json", _ROOT)


def _git_changes(monkeypatch: pytest.MonkeyPatch, paths: tuple[str, ...]) -> None:
    def fake_git(_root: Path, *arguments: str) -> tuple[str, ...]:
        if arguments[0] == "diff":
            return paths
        return () if arguments[0] == "ls-files" else (_BASELINE,)

    monkeypatch.setattr(selection, "_git", fake_git)


def _git(root: Path, *arguments: str) -> None:
    subprocess.run(
        [
            str(fixture_executable("git")),
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@example.invalid",
            "-C",
            str(root),
            *arguments,
        ],
        check=True,
        capture_output=True,
    )


@pytest.mark.parametrize(
    ("changed_path", "expected_components", "expected_trigger"),
    (
        pytest.param(
            "tools/quality/src/kamerton_build/adapters/dotnet.py",
            {"dotnet_educational", "dotnet_optimized", *_TOOLING},
            "shared:dotnet",
            id="dotnet-adapter",
        ),
        pytest.param(
            "tools/test-harness/src/kamerton_benchmark/compiler_inputs/dotnet_source_inputs.py",
            {"dotnet_educational", "dotnet_optimized", *_TOOLING},
            "shared:dotnet",
            id="dotnet-harness-inputs",
        ),
        pytest.param(
            "tools/quality/src/kamerton_build/adapters/rust.py",
            {"rust_educational", "rust_burn", "rust_cubecl", "rust_optimized", *_TOOLING},
            "shared:rust",
            id="rust-adapter",
        ),
        pytest.param(
            "tools/test-harness/src/kamerton_smoke/rust_source_inputs.py",
            {"rust_educational", "rust_burn", "rust_cubecl", "rust_optimized", *_TOOLING},
            "shared:rust",
            id="rust-smoke-inputs",
        ),
        pytest.param(
            "tools/quality/src/kamerton_quality/coverage_rust_build/outputs.py",
            {"rust_educational", "rust_burn", "rust_cubecl", "rust_optimized", *_TOOLING},
            "shared:rust",
            id="rust-coverage-build-subtree",
        ),
        pytest.param(
            "tools/test-harness/src/kamerton_smoke/cpp_build_inputs.py",
            {"cpp_hip", "cpp_kokkos", "hardware_limits_native", *_TOOLING},
            "shared:cpp",
            id="cpp-smoke-inputs",
        ),
        pytest.param(
            "tools/quality/src/kamerton_quality/source_audit/source_audit_cpp.py",
            {"cpp_hip", "cpp_kokkos", "hardware_limits_native", *_TOOLING},
            "shared:cpp",
            id="cpp-source-audit",
        ),
        pytest.param(
            "tools/quality/src/kamerton_build/adapters/julia.py",
            {"julia", *_TOOLING},
            "shared:julia",
            id="julia-adapter",
        ),
        pytest.param(
            "tools/quality/src/kamerton_quality/coverage_julia/coverage_julia.py",
            {"julia", *_TOOLING},
            "shared:julia",
            id="julia-coverage-subtree",
        ),
        pytest.param(
            "tools/quality/src/kamerton_build/adapters/mojo.py",
            {"mojo", *_TOOLING},
            "shared:mojo",
            id="mojo-adapter",
        ),
        pytest.param(
            "tools/quality/src/kamerton_build/adapters/python.py",
            {
                "python_triton",
                "python_jax",
                "python_iree",
                "python_pytorch",
                "canonical_reference",
                *_TOOLING,
            },
            "shared:python",
            id="python-adapter",
        ),
    ),
)
def test_should_select_only_consumer_family_and_tooling_when_family_shared_helper_changes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    changed_path: str,
    expected_components: set[str],
    expected_trigger: str,
) -> None:
    # Given: the live component roster with genuine prior passes and one family-specific helper.
    components = _components()
    baselines = dict.fromkeys((row.component_id for row in components), _BASELINE)
    _git_changes(monkeypatch, (changed_path,))

    # When: ordinary development selection resolves the changed shared helper.
    selected = selection.select_components(
        tmp_path, components, baselines, (_RUNTIME, _RUNTIME), instrumented=False
    )

    # Then: only the declared consumer family plus tooling run, with a single-line reason.
    assert selected.run == expected_components
    assert selected.kept == dict.fromkeys(baselines.keys() - expected_components, _BASELINE)
    assert not selected.requires_full
    assert selected.triggers == (expected_trigger,)
    reason = selected.selection_reason()
    assert "\n" not in reason
    assert reason.startswith("selection_reason: ")
    assert f"triggers={expected_trigger}" in reason
    assert classify_path(changed_path, components, instrumented=False) == expected_trigger


@pytest.mark.parametrize(
    "changed_path",
    (
        pytest.param("spec/quality-gates.json", id="spec-registry"),
        pytest.param("canonical-reference/src/kamerton_canonical/judge.py", id="canonical-ref"),
        pytest.param("tools/quality/src/kamerton_build/cli.py", id="core-frontdoor-cli"),
        pytest.param("tools/quality/src/kamerton_build/execution.py", id="core-frontdoor-exec"),
        pytest.param("tools/quality/src/kamerton_quality/csharp/audit.py", id="shared-lexical"),
        pytest.param(
            "tools/quality/src/kamerton_quality/coverage_cpp/coverage_cpp_environment.py",
            id="cross-family-coverage-env",
        ),
        pytest.param(
            "tools/quality/src/kamerton_quality/unmapped_shared_helper.py",
            id="unknown-quality-module",
        ),
        pytest.param(
            "tools/test-harness/src/kamerton_smoke/unmapped_smoke_helper.py",
            id="unknown-smoke-module",
        ),
        pytest.param(
            "tools/test-harness/src/kamerton_smoke/shared_code_map.py",
            id="shared-code-map-itself-fails-closed",
        ),
        pytest.param(
            "tools/quality/src/kamerton_quality/development/selection_explanation.py",
            id="selection-explainer-itself-fails-closed",
        ),
        pytest.param("unmapped-top-level-file.txt", id="unknown-top-level"),
    ),
)
def test_should_fail_closed_to_all_families_when_unknown_or_crosscutting_shared_path_changes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    changed_path: str,
) -> None:
    # Given: the live component roster with genuine prior passes and one cross-cutting/unknown file.
    components = _components()
    baselines = dict.fromkeys((row.component_id for row in components), _BASELINE)
    _git_changes(monkeypatch, (changed_path,))

    # When: ordinary development selection resolves the uncertain or cross-cutting path.
    selected = selection.select_components(
        tmp_path, components, baselines, (_RUNTIME, _RUNTIME), instrumented=False
    )

    # Then: every registered component runs fail-closed and reports fallback:all-families.
    assert selected.run == set(baselines)
    assert selected.kept == {}
    assert selected.triggers == (FALLBACK_ALL_FAMILIES,)
    assert f"triggers={FALLBACK_ALL_FAMILIES}" in selected.selection_reason()
    assert classify_path(changed_path, components, instrumented=False) == FALLBACK_ALL_FAMILIES


@pytest.mark.parametrize(
    ("changed_paths", "expected_components", "expected_triggers"),
    (
        pytest.param(
            (
                "tools/docs-site/content/index.md",
                "tools/quality/src/kamerton_build/adapters/rust.py",
            ),
            {
                "docs_site",
                "rust_educational",
                "rust_burn",
                "rust_cubecl",
                "rust_optimized",
                *_TOOLING,
            },
            ("docs_site", "shared:rust"),
            id="docs-plus-rust-shared",
        ),
        pytest.param(
            (
                "tools/test-harness/src/kamerton_smoke/cpp_build_inputs.py",
                "tools/quality/src/kamerton_build/adapters/julia.py",
            ),
            {
                "cpp_hip",
                "cpp_kokkos",
                "hardware_limits_native",
                "julia",
                *_TOOLING,
            },
            ("shared:cpp", "shared:julia"),
            id="cpp-plus-julia-shared",
        ),
        pytest.param(
            (
                "tools/quality/src/kamerton_build/adapters/mojo.py",
                "tools/quality/src/kamerton_quality/unmapped_new_helper.py",
            ),
            set(),
            (FALLBACK_ALL_FAMILIES,),
            id="mojo-plus-unknown-fails-closed",
        ),
    ),
)
def test_should_select_exact_union_or_fail_closed_when_mixed_shared_paths_change(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    changed_paths: tuple[str, ...],
    expected_components: set[str],
    expected_triggers: tuple[str, ...],
) -> None:
    # Given: a mixed change combining multiple shared categories or an unmapped shared file.
    components = _components()
    baselines = dict.fromkeys((row.component_id for row in components), _BASELINE)
    expected_run = expected_components or set(baselines)
    _git_changes(monkeypatch, changed_paths)

    # When: ordinary development selection resolves all changed paths together.
    selected = selection.select_components(
        tmp_path, components, baselines, (_RUNTIME, _RUNTIME), instrumented=False
    )

    # Then: scoped rules union cleanly while any unmapped path forces fallback:all-families.
    assert selected.run == expected_run
    assert selected.kept == dict.fromkeys(baselines.keys() - expected_run, _BASELINE)
    assert selected.triggers == expected_triggers
    assert f"triggers={','.join(expected_triggers)}" in selected.selection_reason()


def test_should_fail_closed_when_instrumented_or_partial_roster_omits_target_family() -> None:
    # Given: a Rust-specific shared helper evaluated under instrumented policy or a partial roster.
    components = _components()
    all_ids = {row.component_id for row in components}
    partial = tuple(row for row in components if not row.component_id.startswith("rust_"))
    path = "tools/quality/src/kamerton_build/adapters/rust.py"

    # When: input_consumers evaluates instrumented coverage mode and the Rust-less partial roster.
    instrumented_owners = input_consumers(path, components, instrumented=True)
    partial_owners = input_consumers(path, partial, instrumented=False)

    # Then: both paths fail closed to every available component instead of dropping consumers.
    assert instrumented_owners == all_ids
    assert partial_owners == {row.component_id for row in partial}
    assert classify_path(path, components, instrumented=True) == FALLBACK_ALL_FAMILIES


def test_should_align_changed_shared_when_family_shared_helpers_change(tmp_path: Path) -> None:
    # Given: a git fixture with family-specific shared helpers under tools/quality and test-harness.
    files = (
        "tools/quality/src/kamerton_build/adapters/rust.py",
        "tools/test-harness/src/kamerton_smoke/cpp_build_inputs.py",
        "tools/docs-site/content/index.md",
    )
    for relative in files:
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("base\n", encoding="utf-8")
    _git(tmp_path, "init", "-q", "-b", "main")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "base")
    (tmp_path / "tools/quality/src/kamerton_build/adapters/rust.py").write_text("edit\n")
    components = (
        {"component_id": "docs_site", "path": "tools/docs-site"},
        {
            "component_id": "hardware_limits_native",
            "path": "tools/test-harness/probes/hardware_limits",
        },
        {"component_id": "quality_tools", "path": "tools/quality"},
        {"component_id": "smoke_harness", "path": "tools/test-harness"},
    )
    shared = ("docs_site", "hardware_limits_native", "quality_tools", "smoke_harness")

    # When: changed_shared resolves the Rust-specific shared helper change.
    rust_changed = changed_components.changed_shared(tmp_path, components, shared, "HEAD")
    (tmp_path / "tools/quality/src/kamerton_build/adapters/rust.py").write_text("base\n")
    (tmp_path / "tools/test-harness/src/kamerton_smoke/cpp_build_inputs.py").write_text("edit\n")
    cpp_changed = changed_components.changed_shared(tmp_path, components, shared, "HEAD")

    # Then: shared components match each rule's exact tooling/native shared consumers.
    assert rust_changed == {"quality_tools", "smoke_harness"}
    assert cpp_changed == {"hardware_limits_native", "quality_tools", "smoke_harness"}


@dataclass(frozen=True, slots=True)
class _WorkflowCase:
    changed_paths: tuple[str, ...]
    has_prior_state: bool
    expected_run_units: tuple[str, ...]
    expected_triggers: tuple[str, ...]


_ALL_UNITS = (
    "cpp",
    "docs_site",
    "dotnet",
    "julia",
    "mojo",
    "python",
    "rust",
    "shared_python_tooling",
)


def _prepare_workflow_case(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    ordered: tuple[model.Language, ...],
    case: _WorkflowCase,
) -> tuple[session.Session, Path | None, dict[str, object]]:
    attempt = tmp_path / "build/attempt"
    attempt.mkdir(parents=True)
    state_path = tmp_path / "build/state.json"
    if case.has_prior_state:
        state_path.write_text(
            json.dumps(
                {
                    "language_passes": {
                        row.language_id: {
                            "status": "passed",
                            "coverage_status": refactoring.SUSPENDED,
                            "input_digests": {},
                            "coverage_parts": [],
                        }
                        for row in ordered
                    }
                }
            ),
            encoding="utf-8",
        )
    _git_changes(monkeypatch, case.changed_paths)
    monkeypatch.setattr(state, "_ordinary_only", lambda *_args: True)
    monkeypatch.setattr(state, "_producer", lambda *_args: ({"source_commit": _BASELINE}, _RUNTIME))
    monkeypatch.setattr(state, "inputs", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(state, "write_state", lambda *_args: None)
    monkeypatch.setattr(session, "require_unchanged", lambda *_args: _RUNTIME)
    monkeypatch.setattr(
        session, "finish_owned_round", lambda *_args, **_kwargs: {"status": "not_started"}
    )
    monkeypatch.setattr(
        capture,
        "run_ordinary",
        lambda _root, _lang, _comp, output, _covered=None: (output.write_text("{}\n"), True, "")[
            1:
        ],
    )
    monkeypatch.setattr(
        results,
        "finish",
        lambda observed, kept, _current, _decision: (
            {},
            {
                **{row.language.language_id: {"status": "passed"} for row in observed},
                **{name: {"status": "retained_pass"} for name in kept},
            },
        ),
    )
    suspended_policy = refactoring.Policy(dict.fromkeys(refactoring.UNITS, refactoring.SUSPENDED))
    current = session.Session(
        cast(coverage_execution._RunState, SimpleNamespace(root=tmp_path)),
        _RUNTIME,
        {"KAMERTON_SOURCE_COMMIT": _BASELINE, "KAMERTON_SOURCE_TREE": "b" * 40},
        (),
        attempt,
        (),
        coverage_policy=suspended_policy,
    )
    document: dict[str, object] = {
        "schema": "kamerton.language-verification/v1",
        "status": "failed",
        "quick_globals": (),
        "languages": {},
    }
    return current, state_path if case.has_prior_state else None, document


@pytest.mark.parametrize(
    "case",
    (
        pytest.param(
            _WorkflowCase(
                ("tools/quality/src/kamerton_build/adapters/rust.py",),
                True,
                ("rust", "shared_python_tooling"),
                ("shared:rust",),
            ),
            id="rust-shared-helper",
        ),
        pytest.param(
            _WorkflowCase(
                (
                    "tools/docs-site/content/index.md",
                    "tools/test-harness/src/kamerton_smoke/cpp_build_inputs.py",
                ),
                True,
                ("cpp", "docs_site", "shared_python_tooling"),
                ("docs_site", "shared:cpp"),
            ),
            id="mixed-docs-and-cpp-shared",
        ),
        pytest.param(
            _WorkflowCase(
                ("tools/quality/src/kamerton_build/cli.py",),
                True,
                _ALL_UNITS,
                (FALLBACK_ALL_FAMILIES,),
            ),
            id="core-frontdoor-fallback-all",
        ),
        pytest.param(
            _WorkflowCase(
                ("tools/docs-site/content/index.md",),
                False,
                _ALL_UNITS,
                (FALLBACK_ALL_FAMILIES, "state:no-prior-pass"),
            ),
            id="no-prior-state-fallback-all",
        ),
    ),
)
def test_should_emit_one_line_selection_reason_on_stderr_when_workflow_executes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    case: _WorkflowCase,
) -> None:
    # Given: an integrated --changed workflow run with stubbed git diffs and collector seams.
    ordered = model.languages(_components())
    current, state_path, document = _prepare_workflow_case(tmp_path, monkeypatch, ordered, case)

    # When: workflow._execute selects languages and emits its selection explanation.
    exit_code = workflow._execute(current, ordered, _BASELINE, state_path, document)
    captured = capsys.readouterr()

    # Then: stdout stays empty, stderr prints one selection_reason line, and report stores it.
    expected_kept = tuple(
        sorted(row.language_id for row in ordered if row.language_id not in case.expected_run_units)
    )
    expected_line = format_selection_reason(
        case.expected_run_units, expected_kept, case.expected_triggers
    )
    assert exit_code == 0
    assert captured.out == ""
    reason_lines = [
        line for line in captured.err.splitlines() if line.startswith("selection_reason: ")
    ]
    assert reason_lines == [expected_line]
    assert document["selection_reason"] == expected_line
    assert load_json_object(current.attempt / "report.json")["selection_reason"] == expected_line
