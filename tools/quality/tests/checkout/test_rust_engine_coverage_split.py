"""Per-engine Rust development coverage split enforces active engines without changing release."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import cast

import pytest
from kamerton_quality import gate_registry
from kamerton_quality.coverage_core import coverage_gate, coverage_source
from kamerton_quality.coverage_evidence import coverage_raw_reuse, coverage_scope
from kamerton_quality.coverage_execution import (
    coverage_execution,
    coverage_execution_dependencies,
)
from kamerton_quality.coverage_rust import coverage_rust_input, coverage_rust_partial
from kamerton_quality.gate_registry import RegistryError, load_engine_ids
from kamerton_quality.language_verification import (
    capture,
    judgment,
    model,
    refactoring,
    state,
)

from tools.quality.tests.checkout.coverage_restoration_support import (
    PartialWorkflowInputs,
    execute_stubbed_partial_workflow,
)
from tools.quality.tests.checkout.test_development_refactoring import (
    _component,
    _policy,
)
from tools.quality.tests.checkout.test_per_unit_coverage_restoration import (
    NativeFixtureSpec,
    _install_native_fixture,
)

_ROOT = Path(__file__).resolve().parents[4]
_SOURCE = {"KAMERTON_SOURCE_COMMIT": "a" * 40, "KAMERTON_SOURCE_TREE": "b" * 40}


def test_should_enforce_rust_educational_independently_when_committed_registry_loads() -> None:
    # Given: The committed development verification registry on this checkout.
    # When: Build-owned policy loads the eleven verification units.
    policy = refactoring.load(_ROOT)
    # Then: rust_educational is enforced while the other three Rust engines stay suspended.
    assert policy.enabled("rust_educational") is True
    assert policy.enabled("rust_optimized") is False
    assert policy.enabled("rust_burn") is False
    assert policy.enabled("rust_cubecl") is False
    assert policy.enabled("rust") is True
    assert policy.rust_partial is True
    assert policy.enforced_rust_engines == ("rust_educational",)
    assert policy.suspended_rust_engines == ("rust_optimized", "rust_burn", "rust_cubecl")


@pytest.mark.parametrize(
    "bad_coverage",
    (
        pytest.param(
            {
                "dotnet": refactoring.ENFORCED,
                "rust": refactoring.SUSPENDED,
                "cpp": refactoring.SUSPENDED,
                "julia": refactoring.SUSPENDED,
                "python": refactoring.SUSPENDED,
                "mojo": refactoring.SUSPENDED,
                "shared_python_tooling": refactoring.ENFORCED,
                "canonical_reference": refactoring.SUSPENDED,
            },
            id="monolithic-rust-key",
        ),
        pytest.param(
            dict.fromkeys(refactoring.UNITS, refactoring.SUSPENDED)
            | {"rust_burn": "temporarily_unconfigured"},
            id="unknown-third-state-literal",
        ),
    ),
)
def test_should_reject_monolithic_rust_key_or_unknown_state_when_policy_loads(
    tmp_path: Path, bad_coverage: dict[str, str]
) -> None:
    # Given: A malformed development-verification.json using a monolithic rust key or unknown state.
    path = tmp_path / refactoring.POLICY_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"schema": "kamerton.development-verification/v1", "coverage": bad_coverage})
    )
    # When: Build-owned policy validates the committed registry.
    # Then: Loading fails closed with RegistryError.
    with pytest.raises(RegistryError, match="development coverage"):
        refactoring.load(tmp_path)


def test_should_scope_rust_educational_command_and_census_when_siblings_are_suspended() -> None:
    # Given: The live repository COV-001 command and layout with only rust_educational enforced.
    selected = frozenset({"rust_educational"})
    engines = load_engine_ids(_ROOT / "spec/engines.json")
    decision = coverage_gate.load_coverage_decision(
        coverage_execution.default_coverage_paths(_ROOT)
    )
    # When: Partial Rust collector command and source census are scoped to rust_educational.
    commands = coverage_execution_dependencies.registered_part_commands(
        _ROOT, "rust", scope=coverage_scope.CoverageScope(selected)
    )
    argv = cast(list[str], commands[0]["argv"])
    packages = [argv[index + 1] for index in range(len(argv) - 1) if argv[index] == "-p"]
    census = coverage_rust_input.build_census(
        _ROOT, _ROOT / "spec/source-ownership.json", engines, decision, selected_engines=selected
    )
    # Then: Only rust_educational and its twelve shared host crates plus support roots are scoped.
    assert len(commands) == 1
    assert "kamerton-educational" in packages
    assert not (
        {"kamerton-optimized", "kamerton-burn", "kamerton-cubecl", "kamerton-native-inputs"}
        & set(packages)
    )
    assert "--features" not in argv
    assert "--no-default-features" not in argv
    assert coverage_rust_partial.include_auxiliary_wasm(selected) is False
    paths = {row.path for row in census.production}
    assert any(path.startswith("src/rust/educational/src/") for path in paths)
    assert any(path.startswith("src/rust/test_support/") for path in paths)
    assert any(path.startswith("src/rust/runner_support/build_support/") for path in paths)
    assert not any(
        path.startswith(
            (
                "src/rust/optimized/",
                "src/rust/burn/",
                "src/rust/cubecl/",
                "src/rust/native_inputs/",
                "src/rust/wasm/",
            )
        )
        for path in paths
    )


def test_should_scope_features_and_auxiliary_crates_when_engine_subsets_vary() -> None:
    # Given: Distinct proper subsets of the four Rust engines.
    host_pair = frozenset({"rust_educational", "rust_optimized"})
    burn_only = frozenset({"rust_burn"})
    cubecl_only = frozenset({"rust_cubecl"})
    # When: Partial Rust helper resolves commands, crates, roots, and auxiliary wasm eligibility.
    host_roots = coverage_rust_partial.selected_production_roots(_ROOT, host_pair)
    burn_argv = cast(
        list[str],
        coverage_execution_dependencies.registered_part_commands(
            _ROOT, "rust", scope=coverage_scope.CoverageScope(burn_only)
        )[0]["argv"],
    )
    cubecl_argv = cast(
        list[str],
        coverage_execution_dependencies.registered_part_commands(
            _ROOT, "rust", scope=coverage_scope.CoverageScope(cubecl_only)
        )[0]["argv"],
    )
    # Then: Each subset binds its exact feature flags, native_inputs, build_support, and wasm leg.
    assert coverage_rust_partial.include_auxiliary_wasm(host_pair) is True
    assert "src/rust/wasm/src" in host_roots
    assert "kamerton-native-inputs" in burn_argv and "--no-default-features" in burn_argv
    assert "kamerton-burn/cpu,kamerton-burn/fusion,kamerton-burn/rocm" in burn_argv
    assert "kamerton-native-inputs" in cubecl_argv and "--no-default-features" not in cubecl_argv
    assert "kamerton-cubecl/hip" in cubecl_argv
    assert "src/rust/runner_support/build_support" not in (
        coverage_rust_partial.selected_production_roots(_ROOT, burn_only)
    )
    with pytest.raises(ValueError, match="strict subset"):
        coverage_rust_partial.validate_selected_engines(frozenset())
    with pytest.raises(ValueError, match="strict subset"):
        coverage_rust_partial.validate_selected_engines(frozenset(refactoring.RUST_ENGINES))


_RUST_FIXTURE = NativeFixtureSpec(
    part_id="rust",
    source_path="src/rust/educational/src/lib.rs",
    content=b"pub fn sample() -> u32 { 1 }\n",
    owner_engine="rust_educational",
    engine_ids=("rust_burn", "rust_cubecl", "rust_educational", "rust_optimized"),
)


def _install_partial_rust_fixture(
    root: Path, *, covered_statements: int
) -> tuple[coverage_raw_reuse.CoveragePart, dict[str, object]]:
    return _install_native_fixture(root, covered_statements=covered_statements, spec=_RUST_FIXTURE)


@pytest.mark.parametrize(
    ("covered_statements", "expected_exit", "expected_status"),
    (
        pytest.param(92, 0, "passed", id="enforced-passes-floor"),
        pytest.param(79, 1, "failed", id="enforced-below-floor"),
    ),
)
def test_should_judge_only_enforced_rust_engine_when_siblings_are_suspended(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    covered_statements: int,
    expected_exit: int,
    expected_status: str,
) -> None:
    # Given: Only rust_educational is enforced while the other three Rust engines stay suspended.
    policy = _policy(tmp_path, rust_educational=refactoring.ENFORCED)
    ordered = (
        model.Language(
            "rust",
            tuple(_component(engine) for engine in refactoring.RUST_ENGINES),
        ),
    )
    part, decision = _install_partial_rust_fixture(tmp_path, covered_statements=covered_statements)
    # When: Language workflow executes the partially restored Rust unit.
    run = execute_stubbed_partial_workflow(
        tmp_path,
        monkeypatch,
        PartialWorkflowInputs(policy, ordered, part, decision, _SOURCE),
    )
    # Then: Only rust_educational is judged; suspended Rust engines explicitly report uncollected.
    verdict = cast(dict[str, object], cast(dict[str, object], run.document["languages"])["rust"])
    assert run.exit_code == expected_exit
    assert list(run.rust_engine_scopes) == [frozenset({"rust_educational"})]
    assert verdict["status"] == expected_status
    if expected_exit == 0:
        assert verdict["coverage_status"] == "passed"
        assert verdict["enforced_rust_engines"] == ["rust_educational"]
        assert verdict["suspended_rust_engines"] == ["rust_optimized", "rust_burn", "rust_cubecl"]
        breakdown = cast(dict[str, dict[str, object]], verdict["rust_engine_coverage"])
        assert breakdown["rust_educational"] == {"coverage_status": "passed"}
        for suspended in ("rust_optimized", "rust_burn", "rust_cubecl"):
            assert breakdown[suspended] == {
                "coverage_status": refactoring.SUSPENDED,
                "coverage_collected": False,
            }
    else:
        assert "coverage floors failed" in str(verdict["coverage_error"])


def test_should_refuse_retained_partial_rust_pass_when_enforced_engine_subset_changes(
    tmp_path: Path,
) -> None:
    # Given: A retained partial Rust pass recorded with only rust_educational enforced.
    rust = model.Language("rust", tuple(_component(engine) for engine in refactoring.RUST_ENGINES))
    partial_entry = {"enforced_rust_engines": ["rust_educational"]}
    # When: Policy matches {rust_educational}, then expands to include rust_optimized, then all 4.
    _policy(tmp_path, rust_educational=refactoring.ENFORCED)
    matching = state._ordinary_only(tmp_path, rust, partial_entry)
    # Then: Matching subset passes while any expansion to additional Rust engines refuses.
    assert matching is False
    _policy(tmp_path, rust_educational=refactoring.ENFORCED, rust_optimized=refactoring.ENFORCED)
    with pytest.raises(RegistryError, match="mode changed"):
        state._ordinary_only(tmp_path, rust, partial_entry)
    _policy(tmp_path, **dict.fromkeys(refactoring.RUST_ENGINES, refactoring.ENFORCED))
    with pytest.raises(RegistryError, match="mode changed"):
        state._ordinary_only(tmp_path, rust, partial_entry)
    assert state._ordinary_only(tmp_path, rust, {}) is False


def test_should_exclude_suspended_rust_engines_when_approved_tests_are_selected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: Approved duplicate test rows spanning enforced and suspended Rust engines.
    language = model.Language(
        "rust", tuple(_component(engine) for engine in refactoring.RUST_ENGINES)
    )
    monkeypatch.setattr(
        gate_registry,
        "approved_duplicate_tests",
        lambda _root: {
            ("rust_educational", 0): "edu-test",
            ("rust_optimized", 0): "opt-test",
            ("rust_burn", 0): "burn-test",
        },
    )
    # When: Approved duplicate tests are resolved under partial Rust enforcement.
    selected = capture.approved_tests(
        tmp_path,
        language,
        scope=coverage_scope.CoverageScope(frozenset({"rust_educational"})),
    )
    # Then: Only enforced Rust engine test rows are eligible for covered-run reuse.
    assert selected == {("rust_educational", 0): "edu-test"}


def test_should_defer_rust_shared_floors_when_partial_rust_mode_judges_enforced_engine(
    tmp_path: Path,
) -> None:
    # Given: Enforced rust_educational (92%) alongside a shared crate below its 4-engine floor.
    part, decision = _install_partial_rust_fixture(tmp_path, covered_statements=92)
    shared_manifest = tmp_path / "src/rust/determinism/Cargo.toml"
    shared_manifest.parent.mkdir(parents=True, exist_ok=True)
    shared_manifest.write_text('[package]\nname = "kamerton-determinism"\n', encoding="utf-8")
    shared_source = tmp_path / "src/rust/determinism/src/lib.rs"
    shared_source.parent.mkdir(parents=True, exist_ok=True)
    shared_bytes = b"pub fn seed() -> u32 { 2 }\n"
    shared_source.write_bytes(shared_bytes)
    (tmp_path / "spec/quality-gates.json").write_text(
        json.dumps({"shared_component_minimums": {"rust_shared:kamerton-determinism": 9470}})
    )
    files = cast(list[dict[str, object]], part.projection["files"])
    files.append(
        {
            "path": "src/rust/determinism/src/lib.rs",
            "owner": "shared",
            "source_sha256": hashlib.sha256(shared_bytes).hexdigest(),
            "counts": coverage_source.counts_document(
                coverage_source.CoverageCounts(83, 100, 0, 0)
            ),
        }
    )
    language = model.Language(
        "rust", tuple(_component(engine) for engine in refactoring.RUST_ENGINES)
    )
    single_language = model.Language("rust", (_component("rust_educational"),))
    # When: Partial Rust judges rust_educational alone, then full mode judges without deferral.
    partial_result = judgment.judge_language(
        tmp_path,
        language,
        (part,),
        decision,
        scope=coverage_scope.CoverageScope(frozenset({"rust_educational"})),
    )
    full_result = judgment.judge_language(tmp_path, single_language, (part,), decision)
    # Then: Partial mode passes rust_educational and marks shared crate deferred_partial_rust;
    # full mode refuses missing engines on 4-engine Rust and fails the 9470 bps shared floor.
    partial_rows = {
        row["component_id"]: row["status"]
        for row in cast(list[dict[str, object]], partial_result["components"])
    }
    full_rows = {
        row["component_id"]: row["status"]
        for row in cast(list[dict[str, object]], full_result["components"])
    }
    assert partial_result["status"] == "passed"
    assert partial_rows == {
        "rust_educational": "passed",
        "rust_shared:kamerton-determinism": "deferred_partial_rust",
    }
    assert full_result["status"] == "failed"
    assert full_rows["rust_shared:kamerton-determinism"] == "failed"
    with pytest.raises(coverage_gate.CoverageError, match="COV001_ZERO_ENGINE_AFTER_ADMISSION"):
        judgment.judge_language(tmp_path, language, (part,), decision)
