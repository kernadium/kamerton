"""Tiny real Git/Python collector producers for the production language-retention guards."""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
from kamerton_quality import gate_registry
from kamerton_quality.coverage_core import coverage_gate as gate
from kamerton_quality.coverage_core.coverage_source import CensusFile
from kamerton_quality.coverage_evidence import coverage_part_replay as replay
from kamerton_quality.coverage_evidence import coverage_raw_reuse as reuse
from kamerton_quality.coverage_execution import coverage_execution
from kamerton_quality.coverage_execution import coverage_execution_dependencies as dependencies
from kamerton_quality.coverage_execution import coverage_python_core as core
from kamerton_quality.coverage_execution.coverage_python_core_policy import SUITES
from kamerton_quality.development.development_runtime import RuntimeIdentity
from kamerton_quality.gate_registry import QualityComponent, SourceBudgets, load_json_object
from kamerton_quality.language_verification import (
    capture,
    judgment,
    model,
    reporting,
    session,
    state,
)

from tools.quality.tests.coverage_core.coverage_core_test_support import SUITE, install_decision
from tools.quality.tests.native_toolchains.fixture_host_support import (
    fixture_executable,
    stage_fixture_git,
)
from tools.quality.tests.native_toolchains.fixture_host_support import fixture_git as git

SOURCE = "canonical-reference/src/kamerton_canonical/value.py"
_IREE_SOURCE = "src/python/iree/src/kamerton_iree/value.py"


@dataclass(frozen=True)
class Producer:
    root: Path
    language: model.Language
    entry: dict[str, object]
    runtime: RuntimeIdentity
    part: reuse.CoveragePart
    toolchain: Path


def observe_toolchain(path: Path) -> RuntimeIdentity:
    return RuntimeIdentity(
        "sha256:" + gate.sha256_bytes(b"fixture-shared-version-census"),
        {
            "python": sys.version,
            "python_fixture::fixture-tool": path.read_text(),
            "python_iree::fixture-tool": path.read_text(),
        },
        "fixture-kernel",
        "fixture-driver",
    )


def _configuration(root: Path, source_root: str) -> None:
    policy_path = root / "spec/decisions/COV-001.json"
    policy = dict(load_json_object(policy_path))
    denominator = cast(dict[str, object], policy["denominator"])
    python = cast(dict[str, object], denominator["python"])
    python["production_roots"] = [source_root]
    exclusions = cast(dict[str, object], python["type_scaffolding_exclusions"])
    patterns = cast(list[str], exclusions["patterns"])
    gate.write_canonical_json(policy_path, policy)
    config = root / "spec/coverage/python.coveragerc"
    config.parent.mkdir()
    config.write_text(
        "[run]\nbranch = true\nrelative_files = true\nparallel = true\npatch =\n    subprocess\n"
        "source = " + source_root + "\n\n[report]\nprecision = 6\nskip_empty = false\n"
        "include_namespace_packages = true\nexclude_lines =\n"
        + "\n".join("    " + pattern for pattern in patterns)
        + "\npartial_branches =\n    (?!)\n"
    )


def _repository(root: Path, *, below_floor: bool) -> tuple[CensusFile, tuple[str, ...]]:
    root.mkdir()
    # Match the real repository's owned generated-output root, not any source exclusion.
    (root / ".gitignore").write_text("/build/\n")
    install_decision(root)
    registry = root / "spec/quality-gates.json"
    gate.write_canonical_json(
        registry, {"shared_component_minimums": {"canonical_reference": 9834}}
    )
    relative = _IREE_SOURCE if below_floor else SOURCE
    source = root / relative
    source.parent.mkdir(parents=True)
    source.write_text("value = 1\n" + ("def unexecuted():\n    return 2\n" if below_floor else ""))
    (root / "test_value.py").write_text(
        "import runpy\ndef test_value():\n    assert runpy.run_path('"
        + relative
        + "')['value'] == 1\n"
    )
    _configuration(root, source.parent.relative_to(root).as_posix())
    git(root, "init", "--quiet")
    stage_fixture_git(root)
    git(root, "add", ".")
    git(
        root,
        "-c",
        "user.name=Fixture",
        "-c",
        "user.email=fixture@example.invalid",
        "commit",
        "-qm",
        "actual tiny source",
    )
    content = source.read_bytes()
    owner = "engine:python_iree" if below_floor else "shared"
    census = CensusFile(relative, len(content), hashlib.sha256(content).hexdigest(), owner)
    return census, (sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "test_value.py")


def _commands(
    directory: Path, ordinary: tuple[str, ...], *, suite: str = SUITE
) -> tuple[dict[str, object], ...]:
    prefix = (sys.executable, "-m", "coverage")
    data = "--data-file=" + str(directory / "collector-data")
    return (
        {
            "id": suite,
            "argv": [
                *prefix,
                "run",
                "--rcfile=spec/coverage/python.coveragerc",
                data,
                *ordinary[1:],
            ],
        },
        {
            "id": "python_canonical_suite_coverage_combine",
            "argv": [
                *prefix,
                "combine",
                "--rcfile=spec/coverage/python.coveragerc",
                data,
            ],
        },
        {
            "id": "python_canonical_suite_coverage_json",
            "argv": [
                *prefix,
                "json",
                "--rcfile=spec/coverage/python.coveragerc",
                data,
                "-o",
                str(directory / "canonical.json"),
            ],
        },
        {
            "id": "python_coverage_json",
            "argv": [
                *prefix,
                "json",
                "--rcfile=spec/coverage/python.coveragerc",
                data,
                "-o",
                str(directory / "raw.json"),
            ],
        },
    )


def _execute(root: Path, commands: tuple[dict[str, object], ...]) -> tuple[dict[str, object], ...]:
    environment = {
        **os.environ,
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    framework = Path(core.__file__).resolve().parents[5]
    environment["PYTHONPATH"] = ":".join(
        str(framework / path)
        for path in ("tools/quality/src", "tools/test-harness/src", "canonical-reference/src")
    )
    observed: list[dict[str, object]] = []
    for command in commands:
        identifier, argv = str(command["id"]), tuple(cast(list[str], command["argv"]))
        result = subprocess.run(
            core.wrapped_argv(root, identifier, argv),
            cwd=root,
            env=environment,
            capture_output=True,
            timeout=30,
            check=False,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        row = {**command, "observed_exit": result.returncode}
        if identifier in SUITES:
            marker, stderr = core.observation(result.stderr, identifier)
            assert not stderr and marker["actual_core"] == "SysMonitor"
            row["python_coverage_core"] = marker
        observed.append(row)
    return tuple(observed)


def _part(
    root: Path,
    directory: Path,
    observed: tuple[dict[str, object], ...],
    runtimes: tuple[RuntimeIdentity, RuntimeIdentity],
    source: CensusFile,
) -> reuse.CoveragePart:
    raw_names = {"raw": directory / "raw.json", "canonical_raw": directory / "canonical.json"}
    bindings = {
        "build/coverage/python/coverage.json": gate.sha256_bytes(raw_names["raw"].read_bytes()),
        "build/coverage/python/canonical-suite-coverage.json": gate.sha256_bytes(
            raw_names["canonical_raw"].read_bytes()
        ),
    }
    execution = directory / "execution.json"
    context = reuse.source_environment(root, {"PATH": str(fixture_executable("git").parent)})
    gate.write_canonical_json(
        execution,
        {
            "schema": "kamerton.coverage-part-execution/v1",
            "source_commit": context["KAMERTON_SOURCE_COMMIT"],
            "source_tree": context["KAMERTON_SOURCE_TREE"],
            "before": asdict(runtimes[0]),
            "after": asdict(runtimes[1]),
            "commands": observed,
            "raw_bindings": bindings,
        },
    )
    census = directory / "census.json"
    production = gate.census_document((source,))
    gate.write_canonical_json(
        census,
        {
            "production": production,
            "input_digests": {
                "source_census_sha256": gate.sha256_bytes(gate.canonical_json_bytes(production))
            },
        },
    )
    records = {
        **raw_names,
        "before": execution,
        "after": execution,
        "observations": execution,
        "log": execution,
        "census": census,
    }
    return reuse.record_part(
        root,
        "python",
        directory.parent.name,
        reuse.PartCapture({}, observed, tuple(records.values()), {}, records),
    )


def _register_fixture(
    monkeypatch: pytest.MonkeyPatch, language: model.Language, source: CensusFile
) -> None:
    # Only registration/source census are authored to this tiny project. Retention, hashing,
    # Git, ordinary execution, actual SysMonitor, raw replay and unchanged floor judges are real.
    monkeypatch.setattr(replay, "validate_quality_registry", lambda *_args: language.components)
    monkeypatch.setattr(reporting, "validate_quality_registry", lambda *_args: language.components)
    monkeypatch.setattr(
        gate_registry, "validate_quality_registry", lambda *_args: language.components
    )
    engines = (source.owner.removeprefix("engine:"),) if source.owner.startswith("engine:") else ()
    monkeypatch.setattr(judgment, "load_engine_ids", lambda *_args: engines)
    monkeypatch.setattr(gate, "build_census", lambda *_args: ((source,), ()))


def produce(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    below_floor: bool = False,
    tool_version: str = "fixture-tool-version-1",
) -> Producer:
    root = tmp_path / "source"
    source, ordinary = _repository(root, below_floor=below_floor)
    directory = root / "build/attempt-current/python"
    directory.mkdir(parents=True)
    tool = tmp_path / "toolchain.identity"
    tool.write_text(tool_version)
    runtime = observe_toolchain(tool)
    component = QualityComponent(
        "python_iree" if below_floor else "python_fixture",
        "interpreted",
        Path(source.path).parent,
        {"test": (ordinary,)},
        SourceBudgets(450, 80, 300, 10),
    )
    language = model.Language("python", (component,))
    _register_fixture(monkeypatch, language, source)
    # The fixture's literal test command stands in for the registered IREE row, which would run
    # in the closed SDK child; this fixture checks retention, not that child.
    closed = gate_registry._CLOSED_TEST_COMPONENTS - {"python_iree"}
    monkeypatch.setattr(gate_registry, "_CLOSED_TEST_COMPONENTS", closed)
    commands = _commands(
        directory, ordinary, suite="python_iree_coverage_run" if below_floor else SUITE
    )
    monkeypatch.setattr(
        dependencies, "registered_part_commands", lambda *_args, **_kwargs: commands
    )
    observed = _execute(root, commands)
    passed, error = capture.run_ordinary(root, language, "HEAD", directory / "ordinary.jsonl")
    assert passed and error is None
    after = observe_toolchain(tool)
    part = _part(root, directory, observed, (runtime, after), source)
    context = reuse.source_environment(root, {"PATH": str(fixture_executable("git").parent)})
    current = session.Session(
        cast(coverage_execution._RunState, SimpleNamespace(root=root)),
        runtime,
        context,
        (),
        directory.parent,
        (),
        None,
    )
    entry = (
        reporting.pass_entry(
            root, language, current, reporting.LanguageProof(directory, (part,), after)
        )
        if runtime.reusable(language.component_ids)
        else {}
    )
    state_path = directory.parent / "language-state.json"
    state.write_state(state_path, {"python": entry} if entry else {})
    stored = cast(dict[str, dict[str, object]], state.load_state(state_path)["language_passes"])
    return Producer(root, language, stored.get("python", {}), runtime, part, tool)


def commit_unrelated_source(root: Path) -> None:
    unrelated = root / "src/julia/other.jl"
    unrelated.parent.mkdir(parents=True)
    unrelated.write_text("const unrelated = 1\n")
    git(root, "add", "src/julia/other.jl")
    git(
        root,
        "-c",
        "user.name=Fixture",
        "-c",
        "user.email=fixture@example.invalid",
        "commit",
        "-qm",
        "unrelated engine",
    )


def foreign_part(producer: Producer, monkeypatch: pytest.MonkeyPatch) -> reuse.CoveragePart:
    """Collect a real successful owning part at another commit with the same consumed inputs."""
    commit_unrelated_source(producer.root)
    directory = producer.root / "build/attempt-foreign/python"
    directory.mkdir(parents=True)
    commands = _commands(directory, producer.language.components[0].gates["test"][0])
    monkeypatch.setattr(
        dependencies, "registered_part_commands", lambda *_args, **_kwargs: commands
    )
    before = observe_toolchain(producer.toolchain)
    observed = _execute(producer.root, commands)
    content = (producer.root / SOURCE).read_bytes()
    source = CensusFile(SOURCE, len(content), hashlib.sha256(content).hexdigest(), "shared")
    return _part(
        producer.root, directory, observed, (before, observe_toolchain(producer.toolchain)), source
    )
