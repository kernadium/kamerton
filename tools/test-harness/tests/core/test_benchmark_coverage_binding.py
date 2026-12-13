"""Fake-only controls for the exact forced-build prerequisite and counted real case."""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest
from benchmark_support import LOAD_SAFE_SUBPROCESS_TIMEOUT_SECONDS, tiny_dotnet_cell
from benchmark_train_support import coverage_built_runner
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    load_json,
    require_array,
    require_object,
)
from kamerton_benchmark.models import BenchmarkCell, load_plan
from kamerton_benchmark.runtime.dotnet_adapters import dotnet_adapter
from kamerton_benchmark.storage.store import FileStore
from kamerton_quality.coverage_core import coverage_gate
from kamerton_quality.coverage_dotnet import coverage_dotnet_build
from kamerton_quality.gate_registry import validate_quality_registry
from ordinary_preparation_support import PROFILE, prepare_training

import core.test_benchmark_ordinary_train as ordinary_tests

_ROOT = Path(__file__).resolve().parents[4]
_INPUT_SHA = "1" * 64
_CASE = "test_should_replay_functional_transactions_when_real_educational_untimed_smoke_runs"
_MARKER = "coverage_bound_dotnet_educational_train"
_SELECTION = "not " + _MARKER


@pytest.mark.parametrize(
    "engine_id",
    [
        pytest.param("dotnet_educational", id="educational-changed-profile"),
        pytest.param("dotnet_optimized", id="optimized-changed-profile"),
    ],
)
def test_should_refuse_preparation_when_profile_changes_after_plan_binding(
    tmp_path: Path, engine_id: str
) -> None:
    # Given: an authentic plan and a test-owned profile with one altered source-locator field.
    profile = load_json(_ROOT / PROFILE, "current profile")
    profile["source_literals"] = "TEST_ONLY_CHANGED_SOURCE_LOCATOR"
    path = tmp_path / "source" / PROFILE
    path.parent.mkdir(parents=True)
    path.write_bytes(canonical_json_bytes(profile))
    store = FileStore(tmp_path / "state")
    try:
        # When: real preparation authenticates the retained profile before any engine invocation.
        with pytest.raises(BenchmarkError, match="queued profile binding differs") as caught:
            prepare_training(
                path.parents[2], store, store.root / "bundle", _cell(engine_id, tmp_path), _NoInit()
            )
        # Then: the existing profile-mismatch refusal fires, never a numerical or worker result.
        assert caught.value.code == "BENCH_TRAIN_PROFILE"
    finally:
        store.close()


class _NoInit:
    """An invalid profile must never reach this test-only worker boundary."""

    def execute(
        self, relative_work_directory: str, timeout_seconds: int, operation: str = "capabilities"
    ) -> JsonObject:
        raise AssertionError(
            f"profile mismatch reached {operation} in {relative_work_directory} "
            f"with {timeout_seconds}s timeout"
        )


def _cell(engine_id: str, _tmp_path: Path) -> BenchmarkCell:
    return tiny_dotnet_cell(_ROOT, engine_id)


def _write_fake_receipt(root: Path, engine_id: str) -> Path:
    """Explicit fake bytes exercise the existing reader, never a real build receipt claim."""
    artifacts: list[dict[str, object]] = []
    for path in coverage_dotnet_build.consumed_paths(root):
        path.parent.mkdir(parents=True, exist_ok=True)
        content = b"BSJB-fake" if path.suffix == ".pdb" else b"MZ\x90\x00-fake"
        path.write_bytes(content)
        artifacts.append(
            {
                "byte_count": len(content),
                "path": path.relative_to(root).as_posix(),
                "sha256": hashlib.sha256(content).hexdigest(),
            }
        )
    document = coverage_dotnet_build.build_receipt_document(
        coverage_dotnet_build.BuildReceiptInputs(
            _INPUT_SHA,
            ({"argv": ["TEST_ONLY_FAKE_RESTORE"]}, {"argv": ["TEST_ONLY_FAKE_BUILD"]}),
            (0, 0),
            artifacts,
            len(coverage_dotnet_build.project_names()) * 5,
            coverage_dotnet_build.RUNTIME_ATTESTATION_FIXTURE,
            {"byte_count": 1, "path": "/TEST_ONLY_FAKE/dotnet", "sha256": "2" * 64},
        )
    )
    coverage_dotnet_build.write_build_receipt(root, document)
    layout = root / "spec/dotnet-package-layout.json"
    layout.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(_ROOT / "spec/dotnet-package-layout.json", layout)
    row = next(
        require_object(row, "layout engine")
        for row in require_array(load_json(layout, "actual layout")["engines"], "engines")
        if require_object(row, "layout engine")["engine_id"] == engine_id
    )
    executable = require_object(row["executable"], "executable")
    project = root / str(executable["project_path"])
    project.parent.mkdir(parents=True, exist_ok=True)
    project.write_text("<Project />\n", encoding="utf-8")
    apphost = (
        root
        / "build/dotnet/bin"
        / project.parent.name
        / "Release/net11.0"
        / dotnet_adapter(engine_id).executable_name
    )
    apphost.write_bytes(b"TEST_ONLY_FAKE_APPHOST")
    return apphost


def _fake_prebuild(root: Path, monkeypatch: pytest.MonkeyPatch, digest: str = _INPUT_SHA) -> None:
    def fixture_input(
        repository_root: Path, _paths: coverage_gate.CoveragePaths, *, prebuild: bool
    ) -> tuple[str, dict[str, object], tuple[()], tuple[()]]:
        assert repository_root == root and prebuild
        return digest, {}, (), ()

    monkeypatch.setattr(coverage_gate, "coverage_input", fixture_input)


@pytest.mark.parametrize(
    "engine_id",
    [
        pytest.param("dotnet_educational", id="dotnet_educational"),
        pytest.param("dotnet_optimized", id="dotnet_optimized"),
    ],
)
def test_should_close_descriptor_when_fake_current_receipt_is_consumed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, engine_id: str
) -> None:
    # Given: explicit fake artifacts and current input identity, with no build executable.
    apphost = _write_fake_receipt(tmp_path, engine_id)
    _fake_prebuild(tmp_path, monkeypatch)
    monkeypatch.setenv("PATH", "")
    # When: the no-build helper validates the real reader and opens the exact Release apphost.
    with coverage_built_runner(tmp_path, _cell(engine_id, tmp_path)) as (descriptor, digest):
        consumed = os.read(descriptor, len(apphost.read_bytes()))
    # Then: receipt admission and descriptor integrity succeed, and ownership closes the fd.
    assert consumed == apphost.read_bytes()
    assert digest == hashlib.sha256(consumed).hexdigest()
    with pytest.raises(OSError):
        os.fstat(descriptor)


@pytest.mark.parametrize(
    "mutation,expected",
    [
        pytest.param("missing-receipt", "receipt is absent", id="missing-receipt"),
        pytest.param("stale-input", "receipt differs", id="stale-prebuild-identity"),
        pytest.param("stale-artifact", "receipt differs", id="changed-release-dll"),
        pytest.param("missing-artifact", "regular file is absent", id="missing-release-dll"),
    ],
)
@pytest.mark.parametrize(
    "engine_id",
    [
        pytest.param("dotnet_educational", id="dotnet_educational"),
        pytest.param("dotnet_optimized", id="dotnet_optimized"),
    ],
)
def test_should_refuse_before_execution_when_coverage_binding_is_missing_or_stale(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str, expected: str, engine_id: str
) -> None:
    # Given: a fake forced-build receipt with one missing or stale admission fact.
    _write_fake_receipt(tmp_path, engine_id)
    _fake_prebuild(tmp_path, monkeypatch, "3" * 64 if mutation == "stale-input" else _INPUT_SHA)
    artifact = coverage_dotnet_build.consumed_paths(tmp_path)[0]
    if mutation == "missing-receipt":
        (tmp_path / coverage_dotnet_build.BUILD_RECEIPT_PATH).unlink()
    elif mutation == "stale-artifact":
        artifact.write_bytes(b"MZ\x90\x00-changed")
    elif mutation == "missing-artifact":
        artifact.unlink()
    # When: the existing reader is asked to admit it without any executable launch.
    with (
        pytest.raises(coverage_dotnet_build.DotnetBuildError, match=expected),
        coverage_built_runner(tmp_path, _cell(engine_id, tmp_path)),
    ):
        pytest.fail("stale receipt reached execution")
    # Then: the existing explicit build-skipped refusal law remains fail-closed.
    assert coverage_dotnet_build.DotnetBuildError.rule_id == "COV001_DOTNET_BUILD_SKIPPED"


@pytest.mark.parametrize(
    "engine_id",
    [
        pytest.param("dotnet_educational", id="dotnet_educational"),
        pytest.param("dotnet_optimized", id="dotnet_optimized"),
    ],
)
@pytest.mark.parametrize(
    "mutation",
    [
        pytest.param("missing-alias", id="missing-alias"),
        pytest.param("wrong-configuration", id="wrong-configuration"),
        pytest.param("duplicate-row", id="duplicate-row"),
    ],
)
def test_should_refuse_registered_locator_when_current_receipt_has_adjacent_layout_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, engine_id: str, mutation: str
) -> None:
    # Given: an explicit fake current receipt and the actual selected family locator.
    apphost = _write_fake_receipt(tmp_path, engine_id)
    _fake_prebuild(tmp_path, monkeypatch)
    layout_path = tmp_path / "spec/dotnet-package-layout.json"
    layout = load_json(layout_path, "layout")
    rows = require_array(layout["engines"], "engines")
    selected = next(
        require_object(row, "row")
        for row in rows
        if require_object(row, "row")["engine_id"] == engine_id
    )
    if mutation == "missing-alias":
        apphost.rename(apphost.parent / apphost.parent.parent.parent.name)
    elif mutation == "wrong-configuration":
        selected["configuration_id"] = "wrong_configuration"
    else:
        rows.append(selected)
    layout_path.write_bytes(canonical_json_bytes(layout))
    # When: the no-build helper resolves the registered alias rather than searching old outputs.
    expected = FileNotFoundError if mutation == "missing-alias" else BenchmarkError
    with pytest.raises(expected), coverage_built_runner(tmp_path, _cell(engine_id, tmp_path)):
        pytest.fail("invalid family locator reached execution")
    # Then: receipt availability cannot admit an invalid locator or a normal-apphost fallback.
    if mutation == "missing-alias":
        assert not apphost.exists()
    else:
        assert apphost.is_file()


@pytest.mark.parametrize(
    "mode,expected_exit,expected_text",
    [
        pytest.param("pass", 0, "1 passed", id="named-case-executes"),
        pytest.param("skip", 1, "did not pass every phase", id="named-case-skip-fails"),
        pytest.param("absent", 4, "must contain exactly", id="named-case-absent-fails"),
        pytest.param("deselected", 4, "must contain exactly", id="named-case-filtered-fails"),
        pytest.param("ordinary", 0, "1 passed, 1 deselected", id="declared-ordinary-selection"),
        pytest.param("extra-marker", 4, "must contain exactly", id="marker-cannot-widen-omission"),
        pytest.param("ordinary-extra", 4, "must omit exactly", id="ordinary-omits-exactly-one"),
    ],
)
def test_should_count_exact_case_when_fake_full_root_collection_finishes(
    tmp_path: Path, mode: str, expected_exit: int, expected_text: str
) -> None:
    # Given: a copied narrow pytest hook and fake case body, never an engine invocation.
    shutil.copyfile(Path(__file__).parents[1] / "conftest.py", tmp_path / "conftest.py")
    body = "pytest.skip('TEST_ONLY_FAKE')" if mode == "skip" else "assert True"
    name = _CASE if mode != "absent" else "test_should_accept_when_unrelated_case_runs"
    source = f"import pytest\n@pytest.mark.{_MARKER}\ndef {name}():\n    {body}\n"
    if mode in {"ordinary", "extra-marker", "ordinary-extra"}:
        if mode in {"extra-marker", "ordinary-extra"}:
            source += f"@pytest.mark.{_MARKER}\n"
        source += "def test_should_accept_when_unrelated_case_runs():\n    assert True\n"
    (tmp_path / "test_benchmark_ordinary_train.py").write_text(source, encoding="utf-8")
    command = [sys.executable, "-m", "pytest", "-q", "-c", os.fspath(_ROOT / "pyproject.toml")]
    if mode in {"ordinary", "ordinary-extra"}:
        command.extend(("-m", _SELECTION))
    elif mode == "deselected":
        command.extend(("-k", "unrelated"))
    environment = {**os.environ, "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1", "PYTEST_ADDOPTS": ""}
    # When: only these tiny fake cases run under the same full-root collection hooks.
    completed = subprocess.run(
        [*command, os.fspath(tmp_path)],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
        timeout=LOAD_SAFE_SUBPROCESS_TIMEOUT_SECONDS,
    )
    # Then: missing, skipped or silently filtered coverage cases cannot earn collection PASS.
    assert completed.returncode == expected_exit, completed.stdout + completed.stderr
    assert expected_text in completed.stdout + completed.stderr


def test_should_declare_exact_ordinary_selection_when_registered_commands_are_inspected() -> None:
    # Given: the completed draft registry and explicit local make-test invocation.
    components = validate_quality_registry(_ROOT / "spec/quality-gates.json", _ROOT)
    smoke = next(component for component in components if component.component_id == "smoke_harness")
    command = smoke.gates["test"][1]
    makefile = (_ROOT / "Makefile").read_text(encoding="utf-8")
    # When: the omission rule is read exactly where ordinary selection lives.
    selected = command[command.index("-m", command.index("pytest")) + 1]
    # Then: the single marker is visible, while real capabilities and fake build smoke remain.
    assert selected == _SELECTION
    assert f"-m '{_SELECTION}' tools/quality/tests tools/test-harness/tests" in makefile
    assert command[-1] == "tools/test-harness/tests"


def test_should_require_both_engines_when_retained_real_case_dispatches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: explicitly mocked process boundaries, not real artifacts, receipts or engine evidence.
    selected: list[str] = []
    replayed: list[Path] = []
    fake_descriptor = 123

    @contextmanager
    def fake_runner(root: Path, cell: BenchmarkCell) -> Iterator[tuple[int, str]]:
        assert root == _ROOT
        selected.append(cell.engine_id)
        yield fake_descriptor, "TEST_ONLY_FAKE_DESCRIPTOR_DIGEST"

    def fake_smoke(
        root: Path,
        plan: Path,
        state: Path,
        executable: tuple[int, str],
        *,
        plan_root: Path | None = None,
    ) -> Path:
        descriptor, digest = executable
        assert descriptor == fake_descriptor and digest == "TEST_ONLY_FAKE_DESCRIPTOR_DIGEST"
        actual_root = root if plan_root is None else plan_root
        assert state.name == load_plan(actual_root, plan).cells[0].engine_id
        return state

    monkeypatch.setattr(ordinary_tests, "coverage_built_runner", fake_runner)
    monkeypatch.setattr(ordinary_tests, "_run_bound_untimed_smoke", fake_smoke)
    monkeypatch.setattr(ordinary_tests, "_assert_untimed_replay", replayed.append)
    # When: the unchanged named coverage case dispatches its explicit two-engine body.
    ordinary_tests.test_should_replay_functional_transactions_when_real_educational_untimed_smoke_runs(
        tmp_path
    )
    # Then: both selected plans require separate functional completion and independent replay.
    assert selected == ["dotnet_educational", "dotnet_optimized"]
    assert replayed == [tmp_path / engine_id for engine_id in selected]
