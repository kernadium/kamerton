"""Focused refusal tests for PyTorch lifecycle suite guards and CLI selection."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

from kamerton_canonical.runner.artifacts.content_store import ContentAddressedBundle
from witnesses.pytorch_lifecycle import pytorch_lifecycle_suite
from witnesses.pytorch_lifecycle.pytorch_lifecycle_suite import (
    DeclaredCaseEvaluation,
    _require_graph_sites,
    encode_declared_evidence,
    evaluate_declared_case,
)
from witnesses.pytorch_lifecycle.pytorch_lifecycle_suite_inputs import DeclaredCaseInputs
from witnesses.pytorch_lifecycle.pytorch_lifecycle_transport import FOUR_APPLY_PHASE_COUNT
from witnesses.pytorch_witnesses.pytorch_graph import PyTorchGraphWitnessResult
from witnesses.pytorch_witnesses.pytorch_suite import WitnessCase, load_current_witness_suite

_WORKSPACE = Path(__file__).resolve().parents[3]


def test_should_refuse_omitted_declared_graph_site_when_witness_sites_are_checked() -> None:
    # Given: a declared case requiring stored comparison sites and an empty witness graph result.
    suite = load_current_witness_suite(_WORKSPACE)
    case = next(item for item in suite.cases if item.manifest.numeric_mode == "bf16")
    empty_graph = cast(
        PyTorchGraphWitnessResult,
        SimpleNamespace(forward_stored={}, backward_stored={}),
    )
    # When: _require_graph_sites verifies the produced stored graph inventory.
    # Then: missing declared comparison sites refuse immediately.
    with pytest.raises(ValueError, match="omitted a declared finite stored graph role"):
        _require_graph_sites(case, empty_graph)


def test_should_refuse_unsupported_training_length_when_declared_case_is_evaluated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a training case whose phase count is neither single-apply nor four-apply.
    suite = load_current_witness_suite(_WORKSPACE)
    base_case = next(
        item
        for item in suite.cases
        if item.manifest.numeric_mode == "bf16" and len(item.phases) == FOUR_APPLY_PHASE_COUNT
    )
    two_phase_case = replace(base_case, phases=base_case.phases[:2])
    stub_inputs = cast(
        DeclaredCaseInputs,
        SimpleNamespace(
            context=object(),
            initial_state=object(),
            authorities=(),
        ),
    )
    monkeypatch.setattr(
        pytorch_lifecycle_suite, "load_declared_case_inputs", lambda _s, _c: stub_inputs
    )
    # When: evaluate_declared_case validates the declared training horizon.
    # Then: any training length other than 1 or 4 refuses before stepping.
    with pytest.raises(ValueError, match="declared training length is not single/four apply"):
        evaluate_declared_case(suite, two_phase_case)


def test_should_refuse_multi_phase_graph_only_case_when_declared_case_is_evaluated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a graph-only case declaring more than one phase.
    suite = load_current_witness_suite(_WORKSPACE)
    base_case = next(
        item
        for item in suite.cases
        if item.manifest.numeric_mode == "bf16"
        and item.configuration.optimizer_configuration is None
    )
    two_phase_case = replace(base_case, phases=(base_case.phases[0], base_case.phases[0]))
    stub_inputs = cast(
        DeclaredCaseInputs,
        SimpleNamespace(
            context=None,
            initial_state=None,
            authorities=(),
        ),
    )
    monkeypatch.setattr(
        pytorch_lifecycle_suite, "load_declared_case_inputs", lambda _s, _c: stub_inputs
    )
    # When: evaluate_declared_case validates the declared graph-only phase count.
    # Then: a graph-only case with more than one phase refuses before graph evaluation.
    with pytest.raises(ValueError, match="graph-only case requires exactly one declared phase"):
        evaluate_declared_case(suite, two_phase_case)


@pytest.mark.parametrize(
    ("mode", "message"),
    [
        ("empty", "requires unique nonempty declared cases"),
        ("duplicate", "requires unique nonempty declared cases"),
        ("mixed-suites", "cannot mix suite identities"),
    ],
    ids=("empty-cases", "duplicate-manifest", "mixed-suite-identities"),
)
def test_should_refuse_empty_duplicate_or_mixed_suite_cases_when_evidence_is_encoded(
    mode: str, message: str
) -> None:
    # Given: invalid case collections passed to encode_declared_evidence.
    bundle = ContentAddressedBundle()
    first = cast(
        DeclaredCaseEvaluation,
        SimpleNamespace(
            inputs=SimpleNamespace(
                case=cast(WitnessCase, SimpleNamespace(manifest_sha256="1" * 64)),
                suite_identity="a" * 64,
            )
        ),
    )
    second_suite = cast(
        DeclaredCaseEvaluation,
        SimpleNamespace(
            inputs=SimpleNamespace(
                case=cast(WitnessCase, SimpleNamespace(manifest_sha256="2" * 64)),
                suite_identity="b" * 64,
            )
        ),
    )
    values = (
        ()
        if mode == "empty"
        else ((first, first) if mode == "duplicate" else (first, second_suite))
    )
    # When: encode_declared_evidence validates uniqueness and suite homogeneity.
    # Then: empty, duplicate, and cross-suite inputs fail before encoding any CAS objects.
    with pytest.raises(ValueError, match=message):
        encode_declared_evidence(_WORKSPACE, values, bundle)
    assert not bundle.snapshot()


@pytest.mark.parametrize(
    "rosters",
    [
        ["--roster-id", "1a", "--roster-id", "1a"],
        ["--roster-id", "not-a-roster"],
    ],
    ids=("duplicate-roster", "unknown-roster"),
)
def test_should_refuse_duplicate_or_unknown_roster_when_h1_cli_runs(
    tmp_path: Path, rosters: list[str]
) -> None:
    # Given: the authenticated witness suite and a duplicate or unknown BF16 roster selection.
    suite = load_current_witness_suite(_WORKSPACE)
    cas_dir = tmp_path / "cas"
    # When: pytorch_lifecycle_suite.run parses and validates the requested roster IDs.
    # Then: duplicate or unknown selections fail closed without publishing CAS output.
    with pytest.raises(
        ValueError, match="first witness selection must name distinct current suite cases"
    ):
        pytorch_lifecycle_suite.run(
            [
                "--workspace-root",
                str(_WORKSPACE),
                "--expected-suite-sha256",
                suite.suite_manifest_sha256,
                "--objects",
                str(cas_dir),
                *rosters,
            ]
        )
    assert not cas_dir.exists()
