"""Registry binding, completeness and the registered firing route of the ARCH-001 edge checker."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from kamerton_quality import cli
from kamerton_quality.architecture_edges.architecture_edges_fixtures import (
    RUST_ROOT,
    write_known_good_fixture,
)
from kamerton_quality.architecture_edges.architecture_edges_mutations import (
    CHECKER_ID,
    CONTROL_ID,
    MUTATION_IDS,
)
from kamerton_quality.checker_controls import checker_registry
from kamerton_quality.gate_registry import RegistryError

_REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
_TRIGGER = {
    "condition": (
        "The architecture_edges checker blocks quality check and check-ci "
        "using an explicit per-family known list. New or increased findings and stale "
        "entries fail; each fixing change explicitly shrinks the reviewed list. No "
        "automatic refresh. C++ remains report-only, with every raw finding retained. "
        "Canonical designed-matrix/classification gaps and rust_shared ryu_js "
        "ownership remain known findings, not resolved by this ratchet."
    ),
    "decision_id": "ARCH-001",
    "pointer": "/normative_value/allowed_dependency_edges/5/may_depend_on",
    "revision": 1,
}


def _registry_with(tmp_path: Path, field: str, value: object) -> Path:
    document = json.loads((_REPOSITORY_ROOT / "spec/checker-registry.json").read_bytes())
    entry = next(row for row in document["checkers"] if row["checker_id"] == CHECKER_ID)
    entry[field] = value
    path = tmp_path / "checker-registry.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def test_should_bind_the_exported_denominator_when_the_registry_is_loaded() -> None:
    # Given: the repository's authoritative checker registry
    registry_path = _REPOSITORY_ROOT / "spec/checker-registry.json"
    # When: the registry is loaded and compared with the exported checker
    registry = checker_registry.load_checker_registry(registry_path)
    # Then: the checker, its control and every rule-level mutation are bound exactly once
    assert registry[CHECKER_ID] == MUTATION_IDS
    assert checker_registry._CHECKER_CONTROLS[CHECKER_ID] == CONTROL_ID
    assert len(MUTATION_IDS) == len({*MUTATION_IDS})


def test_should_fire_every_rule_when_the_registered_probe_route_runs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: every registered mutation of the edge checker
    mutation_ids = sorted(MUTATION_IDS)
    # When: each runs through the registered mutation-probe route on its own fixture root
    exits = [
        checker_registry.run_mutation_probe(_REPOSITORY_ROOT, mutation_id, tmp_path / mutation_id)
        for mutation_id in mutation_ids
    ]
    # Then: each exits 1 and reports exactly its own identifier on stderr
    assert exits == [1] * len(mutation_ids)
    assert capsys.readouterr().err.splitlines() == mutation_ids


def test_should_exit_by_audit_status_when_the_report_command_runs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: a known-good fixture and a copy with one seeded kernels-to-runner edge
    clean = write_known_good_fixture(_REPOSITORY_ROOT, tmp_path / "clean")
    seeded = write_known_good_fixture(_REPOSITORY_ROOT, tmp_path / "seeded")
    kernels = seeded / RUST_ROOT / "educational/src/kernels.rs"
    kernels.write_text("use crate::runner::Runner;\n" + kernels.read_text(), encoding="utf-8")
    # When: the registered report command audits both
    exits = [
        cli.main(["architecture-edges", "--repository-root", str(root)]) for root in (clean, seeded)
    ]
    # Then: the clean tree passes, the seeded tree fails and names its finding
    assert exits == [0, 1]
    assert (clean / "build/quality/architecture-edges.json").is_file()
    assert "ARCH_EDGE_FORBIDDEN src/rust/educational/src/kernels.rs:1" in capsys.readouterr().err


def test_should_record_the_activation_trigger_when_the_edge_checker_is_registered() -> None:
    # Given: the repository's checker registry
    document = json.loads((_REPOSITORY_ROOT / "spec/checker-registry.json").read_bytes())
    # When: the edge checker's entry is read
    entry = next(row for row in document["checkers"] if row["checker_id"] == CHECKER_ID)
    # Then: it names the dated next condition exactly, with its operative ARCH-001 pointer
    assert entry["activation_trigger"] == _TRIGGER


@pytest.mark.parametrize(
    ("value", "message"),
    (
        ({"condition": _TRIGGER["condition"]}, "activation trigger fields differ"),
        ({**_TRIGGER, "condition": ""}, "activation trigger text is invalid"),
        ({**_TRIGGER, "pointer": "normative_value"}, "activation trigger pointer is invalid"),
        ({**_TRIGGER, "revision": "9"}, "activation trigger revision is invalid"),
        ({**_TRIGGER, "revision": True}, "activation trigger revision is invalid"),
    ),
    ids=("missing-fields", "empty-condition", "relative-pointer", "text-revision", "bool-revision"),
)
def test_should_refuse_the_registry_when_an_activation_trigger_is_malformed(
    tmp_path: Path, value: object, message: str
) -> None:
    # Given: the edge checker's registry entry with a malformed activation trigger
    path = _registry_with(tmp_path, "activation_trigger", value)
    # When: the registry is loaded
    # Then: loading refuses with the trigger's own reason
    with pytest.raises(RegistryError, match=message):
        checker_registry.load_checker_registry(path)


def test_should_refuse_the_registry_when_a_checker_carries_an_unknown_field(
    tmp_path: Path,
) -> None:
    # Given: a checker entry with a field the registry does not define
    path = _registry_with(tmp_path, "owner", "architecture")
    # When: the registry is loaded
    # Then: the closed entry shape still refuses it
    with pytest.raises(RegistryError, match="checker entry fields differ"):
        checker_registry.load_checker_registry(path)
