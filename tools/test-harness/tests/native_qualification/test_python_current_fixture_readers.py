"""Current-reader plumbing and metadata controls; no answers or device execution are produced."""

import builtins
import hashlib
import importlib
import importlib.util
import json
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import pytest
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.runner.protocol.consumed_versions import (
    ConsumedVersions,
    current_consumed_versions,
)
from native_graph_qualification_comparison import case_members

from native_qualification.cpp_kokkos_optimizer_qualification import (
    OptimizerComparisonSelection,
    golden_optimizer_members,
)

_ROOT = Path(__file__).resolve().parents[4]
_SDK_NAMES = ("triton", "jax", "iree")
_ACTIVE_TOLERANCE_REVISION = 1

_REJECTION_SPEC = importlib.util.spec_from_file_location(
    "canonical_fixture_rejection_test_support",
    _ROOT / "canonical-reference/tests/suite/fixture_rejection_test_support.py",
)
assert _REJECTION_SPEC is not None and _REJECTION_SPEC.loader is not None
_REJECTION_SUPPORT = importlib.util.module_from_spec(_REJECTION_SPEC)
_REJECTION_SPEC.loader.exec_module(_REJECTION_SUPPORT)
rejected_fixture_manifest = cast(
    Callable[[str, str], bytes], _REJECTION_SUPPORT.rejected_fixture_manifest
)


@pytest.fixture
def source_identity(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """Load the actual family metadata helper through a scoped test-only source doorway."""
    monkeypatch.syspath_prepend(str(_ROOT / "src/python/shared/src"))
    return importlib.import_module("kamerton_python_shared.source_identity")


def _host_module(name: str, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """Allow the locked CPU Torch import, but refuse GPU APIs and other framework SDKs."""
    for family in ("shared", "triton", "iree"):
        monkeypatch.syspath_prepend(str(_ROOT / f"src/python/{family}/src"))
    torch = importlib.import_module("torch")
    assert torch.version.cuda is None and torch.version.hip is None

    def refuse_gpu(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("HOST reader attempted GPU backend/device execution")

    for name_to_guard in (
        "_lazy_init",
        "init",
        "is_available",
        "device_count",
        "current_device",
        "synchronize",
        "get_device_properties",
        "get_device_capability",
    ):
        monkeypatch.setattr(torch.cuda, name_to_guard, refuse_gpu)
    original = builtins.__import__

    def guarded_import(
        module: str,
        global_namespace: dict[str, Any] | None = None,
        local_namespace: dict[str, Any] | None = None,
        fromlist: tuple[str, ...] = (),
        level: int = 0,
    ) -> ModuleType:
        if level == 0 and module.partition(".")[0] in _SDK_NAMES:
            raise AssertionError("HOST reader attempted a device/framework SDK import")
        return original(module, global_namespace, local_namespace, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    result = importlib.import_module(name)
    assert not any(module.partition(".")[0] in _SDK_NAMES for module in sys.modules)
    return result


def _actual_subset(engine: str, source_identity: ModuleType) -> ConsumedVersions:
    declaration = source_identity._producer_declaration(_ROOT, engine)
    current = current_consumed_versions().document()
    selected = cast(dict[str, list[str]], declaration["version_keys"])
    return ConsumedVersions(
        **{
            category: tuple((key, current[category][key]) for key in keys)
            for category, keys in selected.items()
        }
    )


@pytest.mark.parametrize("engine", ("python_iree", "python_triton"), ids=("iree", "triton"))
def test_should_join_actual_used_meanings_when_inventory_has_additional_unconsumed_metadata(
    monkeypatch: pytest.MonkeyPatch,
    engine: str,
    source_identity: ModuleType,
) -> None:
    # Given: real declared semantic subsets; the capture API is mocked only as a HOST metadata unit.
    expected = _actual_subset(engine, source_identity)
    calls: list[tuple[Path, str, tuple[str, ...]]] = []

    def capture(
        root: Path, engine_id: str, roots: tuple[str, ...]
    ) -> tuple[dict[str, object], ConsumedVersions]:
        calls.append((root, engine_id, roots))
        return {}, expected

    monkeypatch.setattr(source_identity, "producer_source_metadata", capture)
    generation = current_consumed_versions().document()
    generation["spec_versions"]["unused_test_meaning"] = "synthetic_unconsumed_v1"
    # When: the one family reader validates its actual consumed projection.
    source_identity.require_fixture_generation_versions(
        _ROOT, engine, ("test_owned_root",), generation
    )
    # Then: unused meanings do not become rule-hash equality or another engine's denominator.
    assert calls == [(_ROOT, engine, ("test_owned_root",))]


@pytest.mark.parametrize(
    "category",
    ("spec_versions", "file_format_versions", "protocol_versions"),
    ids=("semantic", "format", "protocol"),
)
@pytest.mark.parametrize("fault", ("missing", "different"), ids=("missing", "different"))
def test_should_refuse_incompatible_used_meanings_when_current_fixture_metadata_is_projected(
    monkeypatch: pytest.MonkeyPatch,
    category: str,
    fault: str,
    source_identity: ModuleType,
) -> None:
    # Given: a real declared IREE subset with one required meaning removed from test metadata.
    expected = _actual_subset("python_iree", source_identity)
    monkeypatch.setattr(source_identity, "producer_source_metadata", lambda *_: ({}, expected))
    generation = expected.document()
    key = next(iter(generation[category]))
    if fault == "missing":
        generation[category].pop(key)
    else:
        generation[category][key] = "synthetic_other_meaning_v1"
    # When: syntax-valid but incomplete metadata reaches the shared subset check.
    # Then: missing actual semantics refuse instead of treating unknown as supported.
    with pytest.raises(ValueError, match="consumed semantic versions"):
        source_identity.require_fixture_generation_versions(_ROOT, "python_iree", (), generation)


def test_should_admit_current_policy_when_only_operative_metadata_is_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: the actual current TOL declaration, with every requested metadata read observed.
    roster = _host_module("kamerton_triton.runner._selftest_roster", monkeypatch)
    active_path = "spec/decisions/TOL-001.json"
    payload = (_ROOT / active_path).read_bytes()
    calls: list[tuple[str, ...]] = []

    def committed(_root: Path, paths: tuple[str, ...]) -> tuple[str, dict[str, bytes]]:
        calls.append(paths)
        assert paths == (active_path,)
        return "test_metadata_only", {active_path: payload}

    monkeypatch.setattr(roster, "committed_sources", committed)
    # When: the real policy preflight runs without a static asset-generation fingerprint.
    result = roster.require_current_tolerance_policy()
    # Then: current admission survives and no obsolete candidate decision file is reopened.
    assert result is None and calls == [(active_path,)]


@pytest.mark.parametrize(
    "fault",
    (
        pytest.param("active_id", id="wrong-decision"),
        pytest.param("revision", id="unsupported-revision"),
        pytest.param("future_revision", id="future-revision"),
        pytest.param("revision_type", id="invalid-revision-type"),
    ),
)
def test_should_refuse_invalid_current_policy_when_metadata_is_admitted(
    monkeypatch: pytest.MonkeyPatch,
    fault: str,
) -> None:
    # Given: one authored metadata defect, never a new tolerance limit or numerical answer.
    roster = _host_module("kamerton_triton.runner._selftest_roster", monkeypatch)
    active_path = "spec/decisions/TOL-001.json"
    active = json.loads((_ROOT / active_path).read_bytes())
    if fault == "active_id":
        active["decision_id"] = "OTHER-001"
    else:
        active["revision"] = (
            _ACTIVE_TOLERANCE_REVISION - 1
            if fault == "revision"
            else _ACTIVE_TOLERANCE_REVISION + 1
            if fault == "future_revision"
            else True
        )

    def committed(_root: Path, paths: tuple[str, ...]) -> tuple[str, dict[str, bytes]]:
        assert paths == (active_path,)
        return "test_metadata_only", {active_path: json.dumps(active).encode()}

    monkeypatch.setattr(roster, "committed_sources", committed)
    # When: the actual current-policy preflight inspects the declaration.
    # Then: removing repository pins never admits a foreign decision or unsupported version.
    with pytest.raises(ValueError, match="selftest"):
        roster.require_current_tolerance_policy()


def test_should_refuse_policy_admission_when_current_metadata_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: the real preflight cannot read its current source-owned policy declaration.
    roster = _host_module("kamerton_triton.runner._selftest_roster", monkeypatch)

    def unavailable(_root: Path, _paths: tuple[str, ...]) -> tuple[str, dict[str, bytes]]:
        raise RuntimeError("current source is unavailable")

    monkeypatch.setattr(roster, "committed_sources", unavailable)
    # When: the actual policy preflight tries to admit those inputs.
    # Then: no default decision, skipped preflight or numerical PASS is substituted.
    with pytest.raises(RuntimeError, match="current source is unavailable"):
        roster.require_current_tolerance_policy()


@pytest.mark.parametrize("consumer", ("graph", "optimizer"), ids=("graph", "optimizer"))
def test_should_refuse_unsupported_case_shape_when_current_harness_member_reader_is_used(
    consumer: str,
    tmp_path: Path,
) -> None:
    # Given: authored rejected namespace metadata, never an archive or current answer.
    payload = rejected_fixture_manifest("case", "namespace")
    digest = hashlib.sha256(payload).hexdigest()
    relative = f"objects/sha256/{digest[:2]}/{digest}"
    path = tmp_path / relative
    path.parent.mkdir(parents=True)
    path.write_bytes(payload)
    reference: dict[str, Any] = {
        "path": relative,
        "byte_count": str(len(payload)),
        "sha256": digest,
    }
    # When: the graph or optimizer consumer uses the existing strict current case decoder.
    # Then: the case decoder refuses unsupported manifest contract identities.
    with pytest.raises(
        CanonicalReferenceError, match="case manifest contract identity is unsupported"
    ):
        if consumer == "graph":
            case_members(tmp_path, reference)
        else:
            golden_optimizer_members(
                OptimizerComparisonSelection(_ROOT, tmp_path, reference, "apply01")
            )


@pytest.mark.parametrize("engine", ("iree", "triton"), ids=("iree", "triton"))
@pytest.mark.parametrize("fault", ("namespace", "generation"), ids=("namespace", "generation"))
def test_should_refuse_unsupported_inventory_when_the_current_decoder_is_used(
    monkeypatch: pytest.MonkeyPatch,
    engine: str,
    fault: str,
    tmp_path: Path,
) -> None:
    # Given: authored rejected metadata at the current generator-owned manifest path.
    module = _host_module(
        {
            "iree": "kamerton_iree.runner.selftest_fixtures",
            "triton": "kamerton_triton.runner._selftest_roster",
        }[engine],
        monkeypatch,
    )
    payload = rejected_fixture_manifest("inventory", fault)
    path = tmp_path / "tests/conformance/selftest-fixtures/manifest.json"
    path.parent.mkdir(parents=True)
    path.write_bytes(payload)
    message = (
        "identity or output encoding is unsupported"
        if fault == "namespace"
        else "generation identity fields"
    )
    # When: the engine's actual entrypoint reaches its strict current decoder, before any SDK use.
    # Then: authenticated malformed metadata never becomes compatible or a numerical answer.
    with pytest.raises(CanonicalReferenceError, match=message):
        if engine == "iree":
            module.prepare_private_selftest_fixtures(tmp_path, ())
        else:
            module.declared_selftest_roster(payload)
