"""Focused tests for the active rust_burn/python_jax manual-core source boundary."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import Any, cast

import pytest
import rfc8785
from kamerton_quality import cli
from kamerton_quality.architecture_edges.architecture_edges_fixtures import (
    write_known_good_gate_fixture,
)
from kamerton_quality.manual_core import manual_core, manual_core_mutations
from kamerton_quality.manual_core.manual_core import check_manual_core

from tools.quality.tests.source_organization.source_budget_test_support import git_comparison_base

_REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
_SCOPE_PATH = "spec/manual-core-scopes.json"
_EXCEPTION_PATH = "spec/manual-core-exceptions.json"
_EXPECTED_FAMILIES = ("rust_burn", "python_jax")
_SHA256_HEX_LENGTH = 64


def _fixture(repository_root: Path) -> Path:
    repository_root.mkdir(parents=True, exist_ok=True)
    return manual_core_mutations._copy_policy(_REPOSITORY_ROOT, repository_root)


def _document(repository_root: Path, logical_path: str = _SCOPE_PATH) -> dict[str, Any]:
    return cast(
        dict[str, Any],
        json.loads((repository_root / logical_path).read_text(encoding="utf-8")),
    )


def _write_scope_document(repository_root: Path, document: dict[str, Any]) -> None:
    (repository_root / _SCOPE_PATH).write_bytes(rfc8785.dumps(cast(Any, document)))


def _write_exception_and_rebind(repository_root: Path, exception_document: dict[str, Any]) -> None:
    serialized = (json.dumps(exception_document, indent=2) + "\n").encode()
    (repository_root / _EXCEPTION_PATH).write_bytes(serialized)
    scope_document = _document(repository_root)
    scope_document["exception_registry"] = {
        "path": _EXCEPTION_PATH,
    }
    _write_scope_document(repository_root, scope_document)


def _write_source(repository_root: Path, logical_path: str, source: str) -> None:
    path = repository_root / logical_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding="utf-8")


def _rule_ids(repository_root: Path) -> tuple[str, ...]:
    return tuple(finding.rule_id for finding in check_manual_core(repository_root).findings)


def test_should_expose_only_checker_when_public_surface_is_inspected() -> None:
    # Given: the active checker module
    # When: its declared public surface is inspected
    exported = manual_core.__all__
    # Then: only the fail-closed checker entry point is exported
    assert exported == ["check_manual_core"]


def test_should_pass_when_registered_source_and_exact_v1_scopes_are_authenticated() -> None:
    # Given: exact exception scopes and the closed registered optimizer-device roles
    serialized = (_REPOSITORY_ROOT / _SCOPE_PATH).read_bytes()
    document = cast(dict[str, Any], json.loads(serialized))
    assert (_REPOSITORY_ROOT / "src/python/jax/src/kamerton_jax").is_dir()
    # When: the public checker authenticates the composed preview repository
    result = check_manual_core(_REPOSITORY_ROOT)
    # Then: the gate passes with its exact closed denominator and byte identity
    assert result.status == "passed"
    assert result.findings == ()
    assert result.family_ids == _EXPECTED_FAMILIES
    assert result.scope_registry_byte_count == len(serialized)
    assert result.scope_registry_sha256 == hashlib.sha256(serialized).hexdigest()
    assert len(result.scope_registry_sha256) == _SHA256_HEX_LENGTH
    assert serialized == rfc8785.dumps(cast(Any, document))
    assert not serialized.endswith(b"\n")
    assert document["scopes"] == [
        {"family_id": "rust_burn", "source_root": "src/rust/burn/src"},
        {"family_id": "python_jax", "source_root": "src/python/jax"},
    ]


def test_should_remain_immutable_when_passing_result_is_returned() -> None:
    # Given: a passing manual-core result
    result = check_manual_core(_REPOSITORY_ROOT)
    # When: a caller tries to mutate it
    field_name = "status"
    # Then: the frozen status cannot be rewritten
    with pytest.raises(FrozenInstanceError):
        setattr(result, field_name, "blocked")


@pytest.mark.parametrize(
    ("mutation", "rule_id"),
    (
        pytest.param("unknown-field", "MCORE_SCOPE_SCHEMA", id="unknown-field"),
        pytest.param("duplicate-json-key", "MCORE_SCOPE_JSON", id="duplicate-json-key"),
        pytest.param("noncanonical", "MCORE_SCOPE_CANONICAL", id="noncanonical"),
        pytest.param("registry-drift", "MCORE_EXCEPTION_POLICY", id="registry-drift"),
        pytest.param("scope-drift", "MCORE_SCOPE_SCHEMA", id="scope-drift"),
    ),
)
def test_should_fail_closed_when_scope_envelope_is_mutated(
    tmp_path: Path, mutation: str, rule_id: str
) -> None:
    # Given: one isolated scope-envelope mutation
    repository_root = _fixture((tmp_path / "repo").resolve())
    document = _document(repository_root)
    if mutation == "unknown-field":
        document["families"] = ["rust_burn", "python_jax"]
        _write_scope_document(repository_root, document)
    elif mutation == "duplicate-json-key":
        serialized = (repository_root / _SCOPE_PATH).read_text(encoding="utf-8")
        revision_token = f'"revision":{document["revision"]}'
        mutated = serialized.replace(revision_token, f"{revision_token},{revision_token}", 1)
        assert mutated != serialized
        (repository_root / _SCOPE_PATH).write_text(
            mutated,
            encoding="utf-8",
        )
    elif mutation == "noncanonical":
        (repository_root / _SCOPE_PATH).write_text(json.dumps(document, indent=2), encoding="utf-8")
    elif mutation == "registry-drift":
        (repository_root / _EXCEPTION_PATH).write_text("{}", encoding="utf-8")
    else:
        document["scopes"][0]["source_root"] = "src/rust"
        _write_scope_document(repository_root, document)
    # When: the checker authenticates the mutated envelope
    result = check_manual_core(repository_root)
    # Then: the mutation fails without acquiring a scope identity
    assert result.status == "failed"
    assert _rule_ids(repository_root) == (rule_id,)
    assert result.family_ids == ()
    assert result.scope_registry_sha256 is None


@pytest.mark.parametrize(
    ("mutation", "rule_id"),
    (
        pytest.param("reversed", "MCORE_EXCEPTION_FAMILIES", id="reversed-families"),
        pytest.param("widened", "MCORE_EXCEPTION_POLICY", id="widened-policy"),
    ),
)
def test_should_reject_when_bound_exception_registry_changes_policy(
    tmp_path: Path, mutation: str, rule_id: str
) -> None:
    # Given: rebound exception bytes whose family order or policy has changed
    repository_root = _fixture((tmp_path / "repo").resolve())
    exception_document = _document(repository_root, _EXCEPTION_PATH)
    entries = exception_document["entries"]
    assert isinstance(entries, list)
    if mutation == "reversed":
        exception_document["entries"] = list(reversed(entries))
    else:
        entries[1]["allowed_scope"] = "all_engine_source"
    _write_exception_and_rebind(repository_root, exception_document)
    # When: the checker derives authority from the rebound registry
    result = check_manual_core(repository_root)
    # Then: exact closed exception semantics reject the change
    assert result.status == "failed"
    assert _rule_ids(repository_root) == (rule_id,)


@pytest.mark.parametrize(
    ("mutation", "rule_id"),
    (
        pytest.param("scope-symlink", "MCORE_SCOPE_PATH", id="scope-symlink"),
        pytest.param("scope-hardlink", "MCORE_SCOPE_FILE", id="scope-hardlink"),
        pytest.param("root-symlink", "MCORE_SCOPE_ROOT", id="root-symlink"),
    ),
)
def test_should_reject_when_registry_identity_uses_aliasing_path(
    tmp_path: Path, mutation: str, rule_id: str
) -> None:
    # Given: a complete fixture with one symlink or hard-link identity mutation
    repository_root = _fixture((tmp_path / "repo").resolve())
    checked_root = repository_root
    scope_path = repository_root / _SCOPE_PATH
    if mutation == "scope-symlink":
        retained = repository_root / "spec/retained-scopes.json"
        scope_path.rename(retained)
        scope_path.symlink_to(retained.name)
    elif mutation == "scope-hardlink":
        os.link(scope_path, repository_root / "spec/scope-alias.json")
    else:
        checked_root = tmp_path / "repo-alias"
        checked_root.symlink_to(repository_root, target_is_directory=True)
    # When: the checker authenticates the aliased path
    result = check_manual_core(checked_root)
    # Then: it fails before any source scope can activate
    assert result.status == "failed"
    assert tuple(finding.rule_id for finding in result.findings) == (rule_id,)


@pytest.mark.parametrize(
    ("logical_path", "source"),
    (
        pytest.param(
            "src/rust/educational/src/bypass.rs",
            "use burn::tensor::Tensor;\n",
            id="outside-exception",
        ),
        pytest.param(
            "src/rust/burn/src/model.rs",
            "use burn::nn::Linear;\n",
            id="delegated-model",
        ),
        pytest.param(
            "src/rust/burn/src/delegated_optimizer.rs",
            "use burn::optim::Adam;\n",
            id="delegated-optimizer",
        ),
    ),
)
def test_should_report_rust_burn_bypass_when_burn_scope_is_exceeded(
    tmp_path: Path, logical_path: str, source: str
) -> None:
    # Given: one Burn dependency that exceeds the exact tensor/autodiff exception
    repository_root = _fixture((tmp_path / "repo").resolve())
    _write_source(repository_root, logical_path, source)
    # When: the rust_burn source boundary is checked
    result = check_manual_core(repository_root)
    # Then: the dedicated rust_burn bypass finding blocks it
    assert result.status == "blocked"
    assert set(_rule_ids(repository_root)) == {"MCORE_RUST_BURN_BYPASS"}


def test_should_pass_when_rust_burn_uses_only_tensor_api(tmp_path: Path) -> None:
    # Given: Burn tensor/autodiff source inside only the authenticated rust_burn root
    repository_root = _fixture((tmp_path / "repo").resolve())
    _write_source(repository_root, "src/rust/burn/src/graph.rs", "use burn::tensor::Tensor;\n")
    # When: the rust_burn source boundary is checked
    result = check_manual_core(repository_root)
    # Then: the exact exception remains admitted
    assert result.status == "passed"


@pytest.mark.parametrize(
    ("logical_path", "source"),
    (
        pytest.param(
            "src/python/other_engine/backward.py",
            "import jax\nvalue = jax.grad\n",
            id="outside-exception",
        ),
        pytest.param(
            "src/python/jax/src/model.py",
            "import jax\nvalue = jax.nn.relu\n",
            id="delegated-layer",
        ),
        pytest.param(
            "src/python/jax/src/optimizer.py",
            "import optax\n",
            id="delegated-optimizer",
        ),
        pytest.param(
            "src/python/jax/src/autodiff.py",
            "import jax\nvalue = jax.value_and_grad\n",
            id="forbidden-entrypoint",
        ),
        pytest.param(
            "src/python/jax/src/autodiff.py",
            "from jax import value_and_grad as derivative\n",
            id="forbidden-entrypoint-alias",
        ),
        pytest.param(
            "src/python/jax/src/operator_boundary.py",
            "import jax\n@jax.custom_vjp\ndef loss(value):\n    return value\n",
            id="missing-defvjp",
        ),
        pytest.param(
            "src/python/jax/src/operator_boundary.py",
            "import jax\n@jax.custom_vjp\ndef loss(value):\n    return value\n"
            "loss.defvjp(lambda value: value, lambda value: value)\n"
            "derived = jax.vjp(loss, 1.0)\n",
            id="raw-vjp-in-operator-boundary",
        ),
    ),
)
def test_should_report_python_jax_bypass_when_jax_exception_is_exceeded(
    tmp_path: Path, logical_path: str, source: str
) -> None:
    # Given: one JAX source use outside its exact derivation exception
    repository_root = _fixture((tmp_path / "repo").resolve())
    _write_source(repository_root, logical_path, source)
    # When: the python_jax source boundary is checked
    result = check_manual_core(repository_root)
    # Then: the dedicated python_jax bypass finding blocks it
    assert result.status == "blocked"
    assert result.findings
    assert all(finding.rule_id == "MCORE_PYTHON_JAX_BYPASS" for finding in result.findings)


def test_should_pass_when_jax_configurations_keep_exact_roles(tmp_path: Path) -> None:
    # Given: one jax.grad route and one registered operator precision-boundary custom VJP
    repository_root = _fixture((tmp_path / "repo").resolve())
    _write_source(
        repository_root,
        "src/python/jax/src/autodiff_configuration.py",
        "import jax\ndef automatic(loss):\n    return jax.grad(loss)\n",
    )
    _write_source(
        repository_root,
        "src/python/jax/src/_operator_autodiff.py",
        "import jax\n@jax.custom_vjp\ndef projection_boundary(value):\n    return value\n"
        "def forward(value):\n    return value, value\n"
        "def backward(residual, gradient):\n    return (residual * gradient,)\n"
        "projection_boundary.defvjp(forward, backward)\n"
        "def bounded_gradient(value):\n    return jax.grad(projection_boundary)(value)\n",
    )
    # When: both python_jax autodiff roles are checked structurally
    result = check_manual_core(repository_root)
    # Then: the bounded jax.grad and operator-boundary custom VJP roles remain admitted
    assert result.status == "passed"


def test_should_fire_each_registered_mutation_when_adjacent_source_changes(
    tmp_path: Path,
) -> None:
    # Given: the exact three manual-core negative controls
    observed: dict[str, str] = {}
    # When: each mutation runs in an isolated repository fixture
    for mutation_id in sorted(manual_core_mutations.MUTATION_IDS):
        fixture = tmp_path / mutation_id.lower()
        fixture.mkdir()
        observed[mutation_id] = manual_core_mutations.run_mutation(
            _REPOSITORY_ROOT, mutation_id, fixture
        )
    # Then: each category reports its own dedicated finding ID
    assert observed == {mutation_id: mutation_id for mutation_id in observed}


def test_should_route_cli_and_make_quality_when_manual_core_is_active(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: the standalone command and Make quality's aggregate command
    write_known_good_gate_fixture(_REPOSITORY_ROOT, tmp_path)
    standalone_root = tmp_path / "standalone"
    standalone_root.mkdir()
    manual_core_mutations._copy_policy(_REPOSITORY_ROOT, standalone_root)
    arguments = cli.build_parser().parse_args(
        ["check-manual-core", "--repository-root", str(standalone_root)]
    )
    makefile = (_REPOSITORY_ROOT / "Makefile").read_text(encoding="utf-8")
    comparison = git_comparison_base(tmp_path)
    calls: list[Path] = []

    def source_checks_pass(root: Path, *checks: object) -> bool:
        calls.append(root)
        assert checks == (manual_core.check_manual_core, comparison)
        return True

    monkeypatch.setattr(cli, "run_source_tree_checks", source_checks_pass)
    monkeypatch.setattr(cli, "validate_quality_registry", lambda *_args: ())
    monkeypatch.setattr(cli, "load_engine_ids", lambda _path: ())
    monkeypatch.setattr(cli, "run_registered_gates", lambda *_args, **_kwargs: True)
    monkeypatch.setattr(cli, "verify_dependency_inventory", lambda _root: None)
    monkeypatch.setattr(cli, "check_dependency_document", lambda _root: None)
    # When: the dedicated CLI and Make-backed aggregate routes execute
    standalone_exit = arguments.handler(arguments)
    aggregate_exit = cli._run_check(
        argparse.Namespace(
            repository_root=tmp_path, require_complete=False, comparison_ref=comparison
        )
    )
    # Then: both routes pass and Make quality remains bound to the checked aggregate
    assert standalone_exit == 0
    assert aggregate_exit == 0
    assert calls == [tmp_path.resolve()]
    assert "quality:\n\t$(QUALITY_ENV) $(PYTHON) -m kamerton_quality check " in makefile
    assert "manual-core passed: families=rust_burn,python_jax" in capsys.readouterr().out


def test_should_run_positive_control_when_registered_jax_source_exists() -> None:
    # Given: the registered JAX preview source and its admitted manual-core exception.
    assert (_REPOSITORY_ROOT / "src/python/jax").is_dir()
    # When: the registered positive control executes
    manual_core_mutations.run_control(_REPOSITORY_ROOT)
    # Then: completion proves the active source control, not physical qualification.
    assert manual_core_mutations.CONTROL_ID == "MCORE_CONTROL"
