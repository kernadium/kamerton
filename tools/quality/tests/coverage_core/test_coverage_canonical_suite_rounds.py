"""Canonical-suite raw binding, publication and interrupted-round controls."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import cast

import pytest
from kamerton_quality.coverage_core import coverage_artifacts
from kamerton_quality.coverage_core.coverage_gate import (
    CoverageError,
    canonical_json_bytes,
    sha256_bytes,
)
from kamerton_quality.coverage_evidence import coverage_observations
from kamerton_quality.coverage_execution import coverage_execution, coverage_failure
from kamerton_quality.coverage_rust import coverage_rust

from tools.quality.tests.coverage_core.coverage_canonical_suite_support import (
    _INPUT_SHA256,
    _ORPHANS,
    _SUITE_COMMAND,
    _SUITE_NAME,
    _SUITE_PATH,
    _boundary_report,
    _official_state,
    _verify_command,
    _write,
    _write_generation,
)
from tools.quality.tests.coverage_core.coverage_core_test_support import (
    install_decision,
    stage_aborted_raw_round,
)


def test_should_carry_the_suite_binding_through_every_later_step_when_a_round_binds_raws(
    tmp_path: Path,
) -> None:
    # Given: the raw reports a canonical-suite round writes, in its command order
    steps = (
        (_SUITE_COMMAND, _SUITE_PATH),
        ("python_triton_coverage_run", None),
        ("python_coverage_json", coverage_artifacts.PYTHON_RAW_PATH),
        ("dotnet_coverlet_tensorpack_json", coverage_artifacts.DOTNET_RAW_PATH),
        ("rust_llvm_cov_json", coverage_rust.RUST_RAW_PATH),
    )
    binding: Mapping[str, object] | None = None
    names: list[tuple[str, ...]] = []
    # When: each producing command writes its report and the executor binds it
    for command_id, relative in steps:
        if relative is not None:
            _write(tmp_path, relative, relative.encode())
        binding = coverage_artifacts.updated_raw_binding(tmp_path, command_id, binding)
        names.append(tuple(sorted(cast(Mapping[str, object], binding))))
    # Then: the canonical-suite binding comes first and travels with every later binding
    suite = "python_canonical_suite"
    assert names == [
        (suite,),
        (suite,),
        ("python", suite),
        ("dotnet", "python", suite),
        ("dotnet", "python", suite, "rust"),
    ]
    assert binding == coverage_artifacts.receipt_raw_binding(tmp_path, True, True, True)


@pytest.mark.parametrize(
    ("changed_before", "message"),
    (
        pytest.param(
            "python_coverage_json",
            "canonical-suite coverage changed before the merged report",
            id="before-merged",
        ),
        pytest.param(
            "dotnet_coverlet_tensorpack_json",
            "Python coverage changed before .NET",
            id="before-dotnet",
        ),
        pytest.param(
            "rust_llvm_cov_json", "prior coverage output changed before Rust", id="before-rust"
        ),
    ),
)
def test_should_refuse_the_round_when_the_suite_report_changes_before_a_later_step(
    tmp_path: Path, changed_before: str, message: str
) -> None:
    # Given: a round bound through the canonical suite, whose report changes before one step
    order = (
        (_SUITE_COMMAND, _SUITE_PATH),
        ("python_coverage_json", coverage_artifacts.PYTHON_RAW_PATH),
        ("dotnet_coverlet_tensorpack_json", coverage_artifacts.DOTNET_RAW_PATH),
        ("rust_llvm_cov_json", coverage_rust.RUST_RAW_PATH),
    )
    binding: Mapping[str, object] | None = None
    for command_id, relative in order[: [row[0] for row in order].index(changed_before)]:
        _write(tmp_path, relative, relative.encode())
        binding = coverage_artifacts.updated_raw_binding(tmp_path, command_id, binding)
    _write(tmp_path, _SUITE_PATH, b"changed after its binding")
    # When: the next producing step binds its report
    with pytest.raises(coverage_artifacts.CoverageArtifactError, match=message):
        # Then: the changed canonical-suite report is refused
        coverage_artifacts.updated_raw_binding(tmp_path, changed_before, binding)


def test_should_refuse_the_suite_binding_when_another_report_was_bound_first(
    tmp_path: Path,
) -> None:
    # Given: a merged Python binding that precedes the canonical-suite command
    _write(tmp_path, coverage_artifacts.PYTHON_RAW_PATH, b"merged")
    _write(tmp_path, _SUITE_PATH, b"suite")
    prior = coverage_artifacts.updated_raw_binding(tmp_path, "python_coverage_json", None)
    # When: the canonical-suite command binds its report
    with pytest.raises(
        coverage_artifacts.CoverageArtifactError, match="bound before the canonical"
    ):
        # Then: the out-of-order binding is refused
        coverage_artifacts.updated_raw_binding(tmp_path, _SUITE_COMMAND, prior)


@pytest.mark.parametrize(
    "symlink",
    (pytest.param(False, id="regular-file"), pytest.param(True, id="symlink")),
)
def test_should_refuse_a_prior_suite_report_when_its_command_is_about_to_run(
    tmp_path: Path, symlink: bool
) -> None:
    # Given: a canonical-suite report path that already holds a file or a symlink
    target = _write(tmp_path, "prior.json", b"{}")
    raw = tmp_path / _SUITE_PATH
    raw.parent.mkdir(parents=True)
    if symlink:
        raw.symlink_to(target)
    else:
        raw.write_bytes(b"{}")
    state = _official_state(tmp_path)
    # When: the executor prepares the canonical-suite command
    with pytest.raises(CoverageError, match="COV001_TAMPERED_RAW: canonical-suite coverage output"):
        # Then: the prior report is refused before the command could overwrite it
        coverage_execution._before_command(state, {"id": _SUITE_COMMAND}, final=False)


def test_should_move_a_created_suite_report_to_its_orphan_path_when_the_round_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: an official round whose canonical-suite command writes its report, then aborts
    state = _official_state(tmp_path)
    commands = ({"argv": ["suite"], "expected_exit": 0, "id": _SUITE_COMMAND}, _verify_command())
    stage_aborted_raw_round(monkeypatch, state, commands, _SUITE_PATH, attempt_digest="b" * 64)
    # When: the round terminates through the controlled-abort path
    with pytest.raises(KeyboardInterrupt):
        coverage_execution.run_execute(tmp_path)
    # Then: the report moved losslessly to its orphan path and the canonical name is free
    orphan = tmp_path / _ORPHANS / ("b" * 64) / "attempt-00000000" / Path(_SUITE_PATH).name
    assert orphan.read_bytes() == b"created by the aborted round"
    assert not (tmp_path / _SUITE_PATH).exists()


def test_should_leave_prior_suite_residue_for_manual_recovery_when_a_round_starts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: canonical-suite residue from a prior hard termination and an official round
    install_decision(tmp_path)
    monkeypatch.setattr(
        coverage_observations,
        "current_reuse_context",
        lambda _root, **_kwargs: {
            key: "a" * (40 if key.startswith("source_") else 64)
            for key in coverage_observations._REUSE_CONTEXT_FIELDS
        },
    )
    residue = _write(tmp_path, _SUITE_PATH, b"hard-termination residue")
    state = _official_state(tmp_path)
    commands = ({"argv": ["suite"], "expected_exit": 0, "id": _SUITE_COMMAND}, _verify_command())
    attempt = tmp_path / "build/coverage/dotnet/failed" / ("c" * 64) / "attempt-00000000"
    monkeypatch.setattr(coverage_failure, "recover_round", lambda _root: None)
    monkeypatch.setattr(coverage_execution, "_prepare_run", lambda _root: (state, commands))
    monkeypatch.setattr(coverage_execution, "_initialize_dotnet_round", lambda *_args: None)
    monkeypatch.setattr(coverage_failure, "quarantine_round", lambda *_args: attempt)
    # When: the round reaches the canonical-suite command
    with pytest.raises(CoverageError, match="canonical-suite coverage output already exists"):
        coverage_execution.run_execute(tmp_path)
    # Then: the refusal consumed nothing and published no orphan
    assert residue.read_bytes() == b"hard-termination residue"
    assert not (tmp_path / _ORPHANS).exists()


def test_should_consume_the_suite_raw_when_its_published_copy_is_identical(
    tmp_path: Path,
) -> None:
    # Given: staged canonical-suite evidence and the canonical-suite raw it retained
    command = _verify_command()
    suite_bytes = b'{"suite":"exact"}'
    _write_generation(
        tmp_path / "build/coverage/evidence-pending" / _INPUT_SHA256,
        {
            "coverage-report.json": canonical_json_bytes(_boundary_report(command)),
            "python-coverage.json": b"{}",
            _SUITE_NAME: suite_bytes,
        },
    )
    raw = _write(tmp_path, _SUITE_PATH, suite_bytes)
    # When: the outer verify exit is observed and the evidence is published
    retained = coverage_execution.finalize_outer_observation(tmp_path, _INPUT_SHA256, command, 0)
    # Then: the generation keeps the report with its checksum line, and the raw is consumed
    sums = (retained / "SHA256SUMS").read_text(encoding="ascii")
    assert f"{sha256_bytes(suite_bytes)}  {_SUITE_NAME}\n" in sums
    assert not raw.exists()


def test_should_keep_the_suite_raw_when_its_published_copy_differs(tmp_path: Path) -> None:
    # Given: staged evidence whose retained canonical-suite report differs from the raw
    command = _verify_command()
    _write_generation(
        tmp_path / "build/coverage/evidence-pending" / _INPUT_SHA256,
        {
            "coverage-report.json": canonical_json_bytes(_boundary_report(command)),
            "python-coverage.json": b"{}",
            _SUITE_NAME: b'{"suite":"retained"}',
        },
    )
    raw = _write(tmp_path, _SUITE_PATH, b'{"suite":"different"}')
    # When: publication finishes and the raw is compared with its published copy
    with pytest.raises(CoverageError, match="retained canonical-suite coverage differs"):
        coverage_execution.finalize_outer_observation(tmp_path, _INPUT_SHA256, command, 0)
    # Then: the differing raw stays for diagnosis
    assert raw.read_bytes() == b'{"suite":"different"}'
