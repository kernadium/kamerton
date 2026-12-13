"""Behavior tests for the concrete Rust COV-001 negative controls."""

from __future__ import annotations

import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import cast

import pytest
from kamerton_quality.checker_controls import checker_registry
from kamerton_quality.coverage_core import coverage_mutations
from kamerton_quality.coverage_core.coverage_gate import write_canonical_json
from kamerton_quality.coverage_core.coverage_source import CoverageCounts
from kamerton_quality.coverage_rust import (
    coverage_rust,
    coverage_rust_environment,
    coverage_rust_input,
    coverage_rust_mutation_runtime,
    coverage_rust_mutations,
)
from kamerton_quality.gate_registry import RegistryError, load_json_object

from tools.quality.tests.coverage_rust.test_coverage_rust_environment import _native_installation

pytestmark = pytest.mark.usefixtures("isolated_rust_source")


@pytest.mark.parametrize(
    "output_environment",
    [pytest.param("base", id="closed-base"), pytest.param("exported", id="collector-exports")],
)
@pytest.mark.parametrize(
    "collection",
    [
        pytest.param("branch-miss", id="branch-miss"),
        pytest.param("complete", id="complete-coverage"),
        pytest.param("failed", id="collector-failure"),
    ],
)
def test_should_isolate_profiles_when_the_external_branch_mutation_executes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    collection: str,
    output_environment: str,
) -> None:
    # Given: an activated shipping target already containing custody-owned evidence.
    repository = Path(__file__).resolve().parents[4]
    production = tmp_path / "shipping-target"
    production.mkdir()
    retained = production / "shipping.profraw"
    retained.write_bytes(b"shipping evidence must stay intact")
    child = {"CARGO_TARGET_DIR": str(production), "PATH": "", "RUSTFLAGS": "unchanged"}
    exports = {
        "LLVM_PROFILE_FILE": str(production / "shipping-%p.profraw"),
        "CARGO_LLVM_COV_TARGET_DIR": str(production),
        "CARGO_LLVM_COV_BUILD_DIR": str(production),
    }
    if output_environment == "exported":
        child.update(exports)
    before = child.copy()
    activated = coverage_rust_environment.RustCoverageEnvironment(
        child, coverage_rust_mutations._fake_host(tmp_path)
    )
    monkeypatch.setattr(
        coverage_rust_mutation_runtime, "_activated_environment", lambda _root: activated
    )
    fixture = tmp_path / "mutation"
    launches: list[tuple[tuple[str, ...], dict[str, object]]] = []

    def launch(argv: tuple[str, ...], **options: object) -> subprocess.CompletedProcess[bytes]:
        launches.append((argv, options))
        environment = cast(Mapping[str, str], options["env"])
        target = (
            Path(environment["LLVM_PROFILE_FILE"]).parent
            if "LLVM_PROFILE_FILE" in environment
            else Path(environment.get("CARGO_LLVM_COV_TARGET_DIR", environment["CARGO_TARGET_DIR"]))
        )
        target.mkdir(parents=True, exist_ok=True)
        for suffix in ("profraw", "profdata"):
            (target / f"cov001_rust_branch_miss.{suffix}").write_bytes(b"fixture profile")
        counts = (
            CoverageCounts(10, 10, 2, 2)
            if collection == "complete"
            else CoverageCounts(9, 10, 1, 2)
        )
        report = coverage_rust_mutations._raw_report(
            fixture / "Cargo.toml", (("src/lib.rs", counts),), counts
        )
        write_canonical_json(fixture / "llvm-cov.json", report)
        return subprocess.CompletedProcess(argv, int(collection == "failed"), b"", b"")

    monkeypatch.setattr(coverage_rust_mutation_runtime.subprocess, "run", launch)
    # When: the actual branch control consumes substituted process output through its real parser.
    observed = coverage_rust_mutation_runtime.execute_branch_miss(repository, fixture)
    # Then: only fixture output placement differs; shipping inputs/outputs and refusal stay intact.
    assert len(launches) == 1
    argv, options = launches[0]
    assert argv[:3] == (activated.host.proxy.as_posix(), "+nightly-2026-08-27", "llvm-cov")
    assert options == {
        "cwd": repository,
        "env": {
            **{name: value for name, value in before.items() if name not in exports},
            "CARGO_TARGET_DIR": str(fixture / "target"),
        },
        "check": False,
        "capture_output": True,
        "shell": False,
    }
    assert child == before and options["env"] is not child
    assert sorted(path.name for path in production.iterdir()) == [retained.name]
    assert retained.read_bytes() == b"shipping evidence must stay intact"
    assert sorted(path.suffix for path in (fixture / "target").iterdir()) == [
        ".profdata",
        ".profraw",
    ]
    assert observed == (
        "COV001_RUST_BRANCH_MISS" if collection == "branch-miss" else "NOT_REJECTED"
    )


@pytest.mark.parametrize("source", ["inherited", "staged"], ids=["inherited", "staged"])
@pytest.mark.parametrize(
    "data_home",
    [
        pytest.param("valid", id="valid-home"),
        pytest.param("missing", id="missing-home"),
        pytest.param("crossed", id="crossed-home"),
    ],
)
def test_should_forward_exact_llvm_home_when_native_mutation_runner_is_reactivated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str, data_home: str
) -> None:
    # Given: the native installation and its authenticated runner input, not a child override.
    root, cargo_home, rustup_home, runner = _native_installation(tmp_path, monkeypatch)
    activated = coverage_rust_environment.activate_rust_environment(
        root, runner, cargo_home, rustup_home
    )
    if data_home == "missing":
        runner.pop("KAMERTON_LLVM_DATA_HOME")
    elif data_home == "crossed":
        runner["KAMERTON_LLVM_DATA_HOME"] = tmp_path.as_posix()
    if source == "staged":
        coverage_rust_mutation_runtime.stage_runner_environment(root, runner, activated)
        monkeypatch.delenv("CARGO_HOME", raising=False)
        monkeypatch.delenv("RUSTUP_HOME", raising=False)
    else:
        monkeypatch.delenv("KAMERTON_LLVM_DATA_HOME", raising=False)
        for name, value in runner.items():
            monkeypatch.setenv(name, value)
    # When: the existing mutation seam reactivates the inherited or retained runner.
    # Then: the exact native home survives, while missing or crossed roots still refuse.
    if data_home == "valid":
        observed = coverage_rust_mutation_runtime._activated_environment(root)
        assert observed == activated
        assert observed.child["XDG_DATA_HOME"] == runner["KAMERTON_LLVM_DATA_HOME"]
        assert "KAMERTON_LLVM_DATA_HOME" not in observed.child
    else:
        with pytest.raises(
            coverage_rust_environment.RustSemanticOverrideError,
            match="caller KAMERTON_LLVM_DATA_HOME root differs",
        ):
            coverage_rust_mutation_runtime._activated_environment(root)


def test_should_use_coverage_compiler_and_unchanged_child_when_clean_control_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: the protected coverage command and an already authenticated Rust child.
    repository_root = Path(__file__).resolve().parents[4]
    decision = load_json_object(repository_root / "spec/decisions/COV-001.json")
    execution = cast(Mapping[str, object], decision["execution"])
    commands = cast(list[dict[str, object]], execution["admitted_language_commands"])
    coverage_argv = cast(
        list[str], next(row["argv"] for row in commands if row["id"] == "rust_llvm_cov_json")
    )
    host = coverage_rust_mutations._fake_host(tmp_path)
    child = {"RUSTFLAGS": "-Z unstable-options -C linker-features=+lld"}
    activated = coverage_rust_environment.RustCoverageEnvironment(child, host)
    monkeypatch.setattr(
        coverage_rust_mutation_runtime, "_activated_environment", lambda _root: activated
    )
    launches: list[tuple[tuple[str, ...], dict[str, object]]] = []

    def launch(argv: tuple[str, ...], **options: object) -> subprocess.CompletedProcess[bytes]:
        launches.append((argv, options))
        return subprocess.CompletedProcess(argv, 0, b"", b"")

    monkeypatch.setattr(coverage_rust_mutation_runtime.subprocess, "run", launch)
    # When: the production control prepares its authenticated absolute Cargo subprocess.
    coverage_rust_mutation_runtime.run_clean_control(repository_root)
    # Then: its compiler follows the real coverage selector, with selection and child intact.
    assert launches == [
        (
            (
                host.proxy.as_posix(),
                coverage_argv[1],
                "test",
                "--manifest-path",
                "src/rust/Cargo.toml",
                "--workspace",
                "--all-targets",
                "--locked",
                "--offline",
                "--target",
                "x86_64-unknown-linux-gnu",
                "--no-run",
            ),
            {
                "cwd": repository_root,
                "env": child,
                "check": False,
                "capture_output": True,
                "shell": False,
            },
        )
    ]
    assert launches[0][1]["env"] is child


def test_should_match_decision_denominators_when_rust_controls_are_declared() -> None:
    # Given: the protected decision that declares the complete Rust mutation denominator
    repository_root = Path(__file__).resolve().parents[4]
    decision = load_json_object(repository_root / "spec/decisions/COV-001.json")
    # When: the implementation checks its exported Rust mutation sets against the decision
    coverage_rust_mutations.require_decision_denominator(decision)
    registry = checker_registry.load_checker_registry(
        repository_root / "spec/checker-registry.json"
    )
    # Then: exactly the twelve candidate-specific identifiers are registered
    registered = frozenset(
        item for item in registry["coverage_gate"] if item.startswith("COV001_RUST_")
    )
    assert registered == coverage_rust_mutations.MUTATION_IDS


def test_should_reject_missing_denominator_when_decision_declares_rust_adapter() -> None:
    # Given: the COV-001 Rust adapter with its specific-control array removed
    repository_root = Path(__file__).resolve().parents[4]
    decision = load_json_object(repository_root / "spec/decisions/COV-001.json")
    mutated = dict(decision)
    controls = dict(cast(Mapping[str, object], decision["negative_controls"]))
    controls.pop("rust_required_ids")
    mutated["negative_controls"] = controls
    # When: the implementation authenticates the incomplete candidate denominator
    with pytest.raises(RegistryError) as caught:
        coverage_rust_mutations.require_decision_denominator(mutated)
    # Then: omission is rejected before registry evidence can claim completeness
    assert str(caught.value) == "COV-001 Rust mutation denominator differs"


def test_should_fire_every_rust_specific_rule_when_adjacent_fixture_runs(
    tmp_path: Path,
) -> None:
    # Given: every candidate-specific Rust mutation and an isolated fixture root
    repository_root = Path(__file__).resolve().parents[4]
    mutation_ids = sorted(coverage_rust_mutations.MUTATION_IDS)
    # When: each mutation crosses the same public seam used by the production adapter
    observed: dict[str, str] = {}
    for mutation_id in mutation_ids:
        fixture = tmp_path / mutation_id.lower()
        fixture.mkdir()
        observed[mutation_id] = coverage_rust_mutations.execute(
            repository_root, mutation_id, fixture
        )
    # Then: every mutation reports its own stable refusal identifier
    assert observed == {mutation_id: mutation_id for mutation_id in mutation_ids}


def test_should_fire_every_generic_rule_when_rust_realization_runs(tmp_path: Path) -> None:
    # Given: every generic control for which COV-001 requires a Rust realization
    repository_root = Path(__file__).resolve().parents[4]
    mutation_ids = sorted(coverage_rust_mutations.GENERIC_MUTATION_IDS)
    # When: each concrete Rust realization executes in isolation
    observed: dict[str, str] = {}
    for mutation_id in mutation_ids:
        fixture = tmp_path / mutation_id.lower()
        fixture.mkdir()
        observed[mutation_id] = coverage_rust_mutations.execute_generic(
            repository_root, mutation_id, fixture
        )
    # Then: all six generic obligations fire through Rust rather than inheritance by assertion
    assert observed == {mutation_id: mutation_id for mutation_id in mutation_ids}


def test_should_withhold_generic_credit_when_rust_realization_does_not_fire(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a passing language-neutral rounding fixture whose Rust realization is ineffective
    repository_root = Path(__file__).resolve().parents[4]
    monkeypatch.setattr(
        coverage_rust_mutations,
        "execute_generic",
        lambda *_arguments: "NOT_REJECTED",
    )
    # When: the conjunctive registered mutation is evaluated
    observed = coverage_mutations.execute_mutation(repository_root, "COV001_ROUNDING", tmp_path)
    # Then: the generic fixture alone cannot claim the cross-language mutation
    assert observed == "NOT_REJECTED"


def test_should_distinguish_missing_source_when_ownership_registry_is_absent(
    tmp_path: Path,
) -> None:
    # Given: a Rust census request whose ownership registry does not exist
    missing_registry = tmp_path / "absent-ownership.json"
    # When: the production Rust census adapter tries to resolve source ownership
    with pytest.raises(coverage_rust.RustMissingSourceReportError) as caught:
        coverage_rust_input.build_census(tmp_path, missing_registry, ())
    # Then: a missing registry remains a missing-source refusal, not a duplicate-owner refusal
    assert caught.value.rule_id == "COV001_RUST_MISSING_SOURCE_REPORT"


def test_should_map_duplicate_owner_when_rust_ownership_rows_repeat(tmp_path: Path) -> None:
    # Given: the concrete Rust ownership fixture with one duplicated exact path
    repository_root = Path(__file__).resolve().parents[4]
    # When: the production Rust census adapter consumes that registry
    observed = coverage_rust_mutations.execute_generic(
        repository_root, "COV001_DUPLICATE_OWNER", tmp_path
    )
    # Then: the language-neutral duplicate-owner identity is preserved exactly
    assert observed == "COV001_DUPLICATE_OWNER"
