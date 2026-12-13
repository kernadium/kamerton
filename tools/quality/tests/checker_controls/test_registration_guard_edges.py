"""Focused negatives for ordinary registration and coverage boundary guards."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
from kamerton_quality.coverage_core import coverage_gate, coverage_source
from kamerton_quality.coverage_cpp import coverage_cpp_input
from kamerton_quality.coverage_evidence import coverage_raw_bindings, coverage_retention_results
from kamerton_quality.coverage_julia import coverage_julia_input
from kamerton_quality.coverage_rust import coverage_rust_environment, coverage_rust_input
from kamerton_quality.manual_core import manual_core_mutations
from kamerton_quality.manual_core._manual_core_scopes import ScopeRegistryError, load_scope_registry
from kamerton_quality.manual_core._manual_core_scopes_native import _arch_engine_id
from kamerton_quality.source_ownership.source_ownership import (
    SourceOwnershipError,
    engine_source_owners,
)

from tools.quality.tests.coverage_rust.test_coverage_rust_environment import (
    _installation,
    _native_installation,
)

pytestmark = pytest.mark.usefixtures("isolated_rust_source")

_REPOSITORY = Path(__file__).resolve().parents[4]


def test_should_refuse_julia_owners_when_designated_entries_are_absent() -> None:
    # Given: an admitted Julia identity without any independently designated owner rows.
    # When: the production ownership-map API is asked to derive that Julia source envelope.
    # Then: it refuses instead of inventing generic Julia directory ownership.
    with pytest.raises(
        SourceOwnershipError, match=r"^designated Julia ownership roots are absent$"
    ):
        engine_source_owners(("julia",))


@pytest.mark.parametrize(
    "mutation",
    ("none", "binding", "source-status", "consumer-projection", "role-projection", "roots"),
    ids=(
        "exact-control",
        "binding",
        "source-status",
        "consumer-projection",
        "role-projection",
        "roots",
    ),
)
def test_should_bind_julia_consumer_only_when_registered_fields_are_source_bound(
    tmp_path: Path, mutation: str
) -> None:
    # Given: the actual admitted registry, documentation and protected optimizer selectors.
    manual_core_mutations._copy_policy(_REPOSITORY, tmp_path)
    path = tmp_path / "spec/decisions/ARCH-001.json"
    decision = json.loads(path.read_bytes())
    ports = decision["normative_value"]["optimizer_device_ports"]
    consumer = next(row for row in ports["consumers"] if _arch_engine_id(row) == "julia")
    role = next(
        row
        for row in ports["enforcement"]["consumer_path_roles"]
        if _arch_engine_id(row) == "julia"
    )
    if mutation == "binding":
        consumer["registered_engine_binding"] = "unregistered_julia"
    elif mutation == "source-status":
        consumer["source_status"] = "designated_unregistered_device_optimizer_consumer"
    elif mutation == "consumer-projection":
        consumer["projection_id"] = "rust"
    elif mutation == "role-projection":
        role["projection_id"] = "rust"
    elif mutation == "roots":
        role["device_program_selector"]["roots"] = ["src/julia/Kamerton/ext"]
    path.write_text(json.dumps(decision))
    # When: the live scope reader independently joins registered Julia to its ARCH row.
    # Then: each crossed field reaches the source-bound guard, while exact input passes.
    if mutation == "none":
        registered = load_scope_registry(tmp_path)
        assert [row.engine_id for row in registered.optimizer_device_roles].count("julia") == 1
    else:
        expected = (
            "requires explicit host, program and adapter files"
            if mutation == "roots"
            else "consumer identity or permissions differ"
        )
        with pytest.raises(
            ScopeRegistryError,
            match=rf"MCORE_SCOPE_BINDING.*Julia optimizer {expected}",
        ):
            load_scope_registry(tmp_path)


def test_should_refuse_supplemental_language_when_raw_receipt_selector_is_unknown(
    tmp_path: Path,
) -> None:
    # Given: an unsupported supplemental language and no collector files to mask its guard.
    # When: the production receipt binder receives that language selector.
    # Then: the closed language denominator refuses before it attempts to load raw reports.
    with pytest.raises(
        coverage_raw_bindings.CoverageArtifactError,
        match=r"^unknown supplemental coverage language$",
    ):
        coverage_raw_bindings.receipt_raw_binding(tmp_path, False, extra_languages=("mojo",))


@pytest.mark.parametrize(
    "native", (False, True), ids=("standard-extra-tools", "native-missing-tool")
)
def test_should_refuse_native_tool_roster_drift_when_cargo_process_is_prepared(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, native: bool
) -> None:
    # Given: an independently activated standard or native host with one crossed tool roster.
    root, cargo_home, rustup_home, runner = (
        _native_installation(tmp_path, monkeypatch) if native else _installation(tmp_path)
    )
    host = coverage_rust_environment.activate_rust_environment(
        root, runner, cargo_home, rustup_home
    ).host
    tools = host.native_tools[:-1] if native else (("c++", host.native_linker),)
    crossed = replace(host, native_tools=tools)
    reason = (
        "^COV001_RUST_ENV_PATH_HOST_SUBSTITUTION: native build tool denominator differs$"
        if native
        else (
            "^COV001_RUST_ENV_PATH_HOST_SUBSTITUTION: "
            "standard Rust PATH contains native build tools$"
        )
    )
    # When: immediate production Cargo process preparation reauthenticates the host.
    # Then: neither a missing native tool nor native policy on the standard host is admitted.
    with pytest.raises(coverage_rust_environment.RustEnvironmentError, match=reason):
        coverage_rust_environment.require_cargo_process_argv(("cargo", "test"), crossed)


def _contribution(language: str, units: int) -> coverage_source.CoverageContribution:
    return coverage_source.CoverageContribution(
        language, coverage_source.CoverageCounts(units, units, 0, 0), {}, (), ()
    )


def test_should_normalize_collector_order_when_language_contributions_are_composed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: collectors return Julia before C++ in the existing production call order.
    monkeypatch.setattr(
        coverage_julia_input,
        "coverage_contributions",
        lambda *_args: (_contribution("julia", 2),),
    )
    monkeypatch.setattr(
        coverage_cpp_input,
        "coverage_contributions",
        lambda *_args: (_contribution("cpp", 1),),
    )
    monkeypatch.setattr(
        coverage_rust_input,
        "coverage_contributions",
        lambda *_args: (),
    )
    # When: production composition canonicalizes those independent collector contributions.
    composed = coverage_retention_results.contributions((), None, None, None, None)
    projection = coverage_retention_results.merge_admitted_contributions(composed, ())
    # Then: the canonical order and complete additive counts are retained.
    assert tuple(row.language_id for row in composed) == ("cpp", "julia")
    assert projection.counts == coverage_source.CoverageCounts(3, 3, 0, 0)


@pytest.mark.parametrize("mutation", ("duplicate", "unsorted"), ids=("duplicate", "unsorted"))
def test_should_refuse_noncanonical_contributions_when_live_coverage_evaluator_is_called(
    tmp_path: Path, mutation: str
) -> None:
    # Given: valid empty raw reports and contributions that cross exactly one order invariant.
    contributions = (
        (_contribution("cpp", 1), _contribution("cpp", 2))
        if mutation == "duplicate"
        else (_contribution("julia", 2), _contribution("cpp", 1))
    )
    document = {"meta": {"version": "7.18.0", "branch_coverage": True}, "files": {}}
    reports = coverage_gate.PythonRawReports(document, document)
    # When: the live evaluator reaches the existing contribution boundary before thresholds.
    # Then: both defensive order halves refuse with the original strict input rule.
    with pytest.raises(
        coverage_gate.CoverageError,
        match=r"COV001_INVALID_INPUT.*language contributions are not unique and sorted",
    ):
        coverage_gate.evaluate_raw_report(tmp_path, reports, (), (), contributions)
