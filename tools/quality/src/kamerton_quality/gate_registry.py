"""Schema, completeness and execution checks for the current quality registry."""

from __future__ import annotations

import importlib
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import partial
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, cast

from kamerton_build import configure_reuse, gpu_authority, process_environment, shared_tools
from kamerton_build.registry import MANDATORY_SHARED_COMPONENT_IDS
from kamerton_smoke.envelope import EngineRegistryError
from kamerton_smoke.envelope import load_engine_ids as _load_engine_ids

from . import fail_fast as _fail_fast
from . import integrated_gpu_authority
from .architecture_edges.architecture_edges_model import ArchitectureEdgeError
from .execution_cancellation import CommandCancelledError, RunCancellation
from .execution_resources import fresh_log_directory, launch_environment, run_forwarded
from .gate_execution import STOPPED_FAIL_FAST, GateRow, run_families
from .no_tests_run import judged_exit
from .resource_classification import gate_resources
from .test_reuse.approved import approved_duplicate_tests, declared_differences

if TYPE_CHECKING:
    from .manual_core.manual_core import ManualCoreResult

from .registry_values import (
    COMPLEXITY_SEMANTICS,
    REQUIRED_COMPILED_GATES,
    REQUIRED_GATES_BY_KIND,
    REQUIRED_INTERPRETED_GATES,
    GateCommands,
    LiteralArgv,
    RegistryError,
    SourceBudgets,
    _parse_budgets,
    add_registry_paths,
    add_repository,
    contained_path,
    load_json_object,
    merge_pre_push_gates,
    parse_pre_push_gates,
    require_exact_fields,
    require_literal_argv,
    require_literal_commands,
    require_registry_gate_declarations,
    require_string,
)

DUPLICATION_COMMAND = (
    ".venv/bin/python",
    "-m",
    "kamerton_quality.duplication",
    "--min-tokens",
    "75",
)


def run_source_tree_checks(
    repository_root: Path,
    manual_core_check: Callable[[Path], ManualCoreResult],
    comparison_ref: str | None = None,
) -> bool:
    """Run active source guards and committed forward reference-answer checks."""

    result = manual_core_check(repository_root)
    for finding in result.findings:
        print(f"{finding.rule_id} {finding.subject}: {finding.message}", file=sys.stderr)
    organization = importlib.import_module(
        "kamerton_quality.source_audit.source_audit"
    ).audit_source_organization(repository_root, comparison_ref)
    for finding in organization:
        print(finding.render(repository_root), file=sys.stderr)
    committed_answers = importlib.import_module(
        "kamerton_benchmark.forward_session.reference.committed_answers"
    ).audit_committed_reference_answers(repository_root)
    for finding in committed_answers:
        print(finding.render(), file=sys.stderr)
    return result.status == "passed" and not organization and not committed_answers


class _TestObservations(Protocol):
    @staticmethod
    def ordinary_test_command(
        root: Path, command: tuple[str, ...], *, coverage: bool, prepare: bool = False
    ) -> tuple[tuple[str, ...], Mapping[str, str]]: ...

    @staticmethod
    def reuse_observation(
        proof: Mapping[str, object],
        command: tuple[str, ...],
        coverage_id: str,
        *,
        repository_root: Path,
    ) -> Mapping[str, object]: ...


@dataclass(frozen=True, slots=True)
class QualityComponent:
    component_id: str
    kind: str
    path: Path
    gates: Mapping[str, GateCommands]
    source_budgets: SourceBudgets
    has_development: bool = False
    pre_push_gates: Mapping[str, GateCommands] = field(default_factory=dict)


def active_component_gates(
    component: QualityComponent, *, pre_push: bool = False
) -> Mapping[str, GateCommands]:
    """Gate commands active for this run: ordinary gates, plus pre_push_gates on release."""
    return (
        merge_pre_push_gates(component.gates, component.pre_push_gates)
        if pre_push
        else component.gates
    )


def require_complete_component_census(
    components: Sequence[QualityComponent],
    engines: tuple[str, ...],
    *,
    comparison_anchors: Sequence[str] = (),
) -> None:
    """Require one quality component for each current engine, shared tool, and anchor."""

    anchor_ids = frozenset(comparison_anchors)
    if anchor_ids & set(engines):
        raise RegistryError("comparison anchor collides with registered engine registry")
    if anchor_ids & MANDATORY_SHARED_COMPONENT_IDS:
        raise RegistryError("comparison anchor collides with mandatory shared component")
    component_ids = {component.component_id for component in components}
    expected = MANDATORY_SHARED_COMPONENT_IDS | set(engines) | anchor_ids
    if component_ids != expected:
        raise RegistryError(
            "aggregate component or engine census differs; every current engine and shared tool "
            "needs exactly one quality component so checks cannot disappear. Fix the declarations "
            "rather than deleting a gate or inventing an empty component. This completeness "
            "invariant is non-waivable; a change to its scope requires a recorded update by the "
            "maintainers."
        )


APPROVED_BUDGETS = SourceBudgets(450, 80, 300, 10)


def load_engine_ids(path: Path, *, repository_root: Path | None = None) -> tuple[str, ...]:
    try:
        return _load_engine_ids(path, repository_root=repository_root)
    except EngineRegistryError as error:
        raise RegistryError(str(error)) from error


def _validate_shared_gpu_free(
    component_id: str,
    component: Mapping[str, object],
    gates: Mapping[str, tuple[LiteralArgv, ...]],
) -> None:
    """Validate an optional top-level proven_gpu_free mark on a non-engine shared component."""
    if "proven_gpu_free" not in component:
        return
    if "development" in component:
        raise RegistryError(f"{component_id}: engine rows place proven_gpu_free inside development")
    if component["proven_gpu_free"] is not True:
        raise RegistryError(f"{component_id}: proven_gpu_free must be true or absent")
    if any(
        "gpu" in gate_resources(component_id, gate_name, argv)
        for gate_name, commands in gates.items()
        for argv in commands
    ):
        raise RegistryError(
            f"{component_id}: proven_gpu_free cannot be set when a gate uses the GPU"
        )


def load_quality_components(path: Path, repository_root: Path) -> tuple[QualityComponent, ...]:
    document = load_json_object(path)
    require_registry_gate_declarations(document)
    raw_components = document["components"]
    if not isinstance(raw_components, list) or not raw_components:
        raise RegistryError("quality registry must contain at least one component")
    components: list[QualityComponent] = []
    for component_number, raw_component in enumerate(raw_components):
        if not isinstance(raw_component, dict):
            raise RegistryError(f"components[{component_number}] must be an object")
        component = cast(Mapping[str, object], raw_component)
        label = f"components[{component_number}]"
        require_exact_fields(
            component,
            frozenset({"component_id", "kind", "path", "gates", "source_budgets"})
            | ({"development"} if "development" in component else set())
            | ({"proven_gpu_free"} if "proven_gpu_free" in component else set())
            | ({"pre_push_gates"} if "pre_push_gates" in component else set()),
            label,
        )
        component_id = require_string(component["component_id"], f"{label}.component_id")
        kind = require_string(component["kind"], f"{label}.kind")
        if kind not in REQUIRED_GATES_BY_KIND:
            raise RegistryError(f"{label}.kind is not admitted")
        component_path = Path(require_string(component["path"], f"{label}.path"))
        contained_path(repository_root, str(component_path), f"{label}.path")
        raw_gates = component["gates"]
        if not isinstance(raw_gates, dict):
            raise RegistryError(f"{label}.gates must be an object")
        gates = {
            gate_name: require_literal_commands(command, f"{label}.gates.{gate_name}")
            for gate_name, command in cast(Mapping[str, object], raw_gates).items()
        }
        if frozenset(gates) != REQUIRED_GATES_BY_KIND[kind]:
            raise RegistryError(f"{component_id} gate set is incomplete")
        if gates["duplication"] != (DUPLICATION_COMMAND,):
            raise RegistryError(
                f"{component_id} duplication gate is not the shared owned-source scan"
            )
        pre_push_gates = parse_pre_push_gates(
            component_id, REQUIRED_GATES_BY_KIND[kind], label, component, gates
        )
        _validate_shared_gpu_free(
            component_id,
            component,
            merge_pre_push_gates(gates, pre_push_gates),
        )
        components.append(
            QualityComponent(
                component_id,
                kind,
                component_path,
                gates,
                _parse_budgets(component["source_budgets"], f"{label}.source_budgets"),
                has_development="development" in component,
                pre_push_gates=pre_push_gates,
            )
        )
    identifiers = [component.component_id for component in components]
    if len(identifiers) != len(set(identifiers)) or identifiers != sorted(identifiers):
        raise RegistryError("quality components must have unique sorted identifiers")
    if any(component.kind == "compiled" for component in components) and (
        "required_compiled_gates" not in document
    ):
        raise RegistryError("required compiled gates are incomplete")
    return tuple(components)


def validate_quality_registry(path: Path, repository_root: Path) -> tuple[QualityComponent, ...]:
    """Validate current declarations, not a private merge-stage byte identity."""
    components = load_quality_components(path, repository_root)
    registered = load_engine_ids(repository_root / "spec/engines.json")
    helper = importlib.import_module("kamerton_quality.package_layouts.python_comparison_anchors")
    try:
        helper.verify_comparison_anchor_registry(
            repository_root, registered, components, require_complete_component_census
        )
    except ArchitectureEdgeError as error:
        raise RegistryError(str(error)) from error
    if any(component.source_budgets != APPROVED_BUDGETS for component in components):
        raise RegistryError("quality source budgets differ")
    return components


_CLOSED_TEST_COMPONENTS = frozenset(
    {
        "canonical_reference",
        "docs_site",
        "python_triton",
        "python_jax",
        "python_iree",
        "quality_tools",
        "dotnet_educational",
        "dotnet_optimized",
    }
)
_CLOSED_TEST_ROWS = frozenset({("smoke_harness", 1)})


def _uses_closed_test_child(row: GateRow) -> bool:
    if row.gate != "test":
        return False
    return row.component.component_id in _CLOSED_TEST_COMPONENTS or (
        (row.component.component_id, row.index) in _CLOSED_TEST_ROWS and row.argv[:1] == ("env",)
    )


@dataclass(frozen=True, slots=True)
class CoveredTests:
    """A coverage run whose results stand in for the approved duplicate test rows.

    Those tests run once, under coverage. Their ordinary rows reuse that run's successful
    observation for the same commit, tree, scope, configuration and execution environment,
    through the existing reuse matcher. When that observation is missing, failed or
    mismatched, the row runs its test as before and records why as reuse_refused.
    """

    approved: Mapping[tuple[str, int], str]
    proof: Mapping[str, object] | None
    require_same_context: Callable[[], None]

    def reuse(
        self, row: GateRow, repository_root: Path, log_directory: Path
    ) -> tuple[Mapping[str, object] | None, str | None]:
        """The covered run's observation for an approved row, or why its reuse was refused."""
        coverage_id = self.approved.get((row.component.component_id, row.index))
        if row.gate != "test" or coverage_id is None:
            return None, None
        observations = cast(
            _TestObservations,
            importlib.import_module("kamerton_quality.coverage_evidence.coverage_observations"),
        )
        try:
            if self.proof is None:
                raise RegistryError("coverage test reuse observation is missing")
            self.require_same_context()
            return observations.reuse_observation(
                self.proof, row.argv, coverage_id, repository_root=repository_root
            ), None
        except Exception as error:  # a refusal runs the test itself; nothing passes silently
            refused = f"{type(error).__name__}: {error}"
        stem = f"{row.component.component_id}.{row.gate}.{row.index}.reuse-refused.log"
        (log_directory / stem).write_text(refused + "\n")
        print(f"coverage test reuse refused; running the test: {refused}", file=sys.stderr)
        return None, refused


@dataclass(frozen=True, slots=True)
class GateRecording:
    """One invocation's per-command output log folder, result observer and covered tests.

    Each command writes `<component>.<gate>.<index>.stdout.log` and `.stderr.log` there, so
    commands running side by side keep separate logs; the result records stay unchanged. A
    refused test reuse also writes `<component>.test.<index>.reuse-refused.log`.
    """

    log_directory: Path
    observe: Callable[[GateRow, Mapping[str, object]], None] | None = None
    covered: CoveredTests | None = None
    fail_fast: bool = False


def _gate_environment() -> dict[str, str]:
    environment = os.environ.copy()
    for name in (
        "KAMERTON_SOURCE_COMMIT",
        "KAMERTON_SOURCE_TREE",
        "KAMERTON_SOURCE_BINDING_REFERENCE",
    ):
        environment.pop(name, None)
    environment["LC_ALL"] = "C.UTF-8"
    environment["PYTEST_ADDOPTS"] = ""
    environment["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    environment["PYTHONHASHSEED"] = "0"
    environment["PYTHONIOENCODING"] = "utf-8"
    environment["PYTHONNOUSERSITE"] = "1"
    environment["PYTHONPATH"] = (
        "canonical-reference/src:canonical-reference:tools/quality/src:tools/test-harness/src"
    )
    environment["MYPYPATH"] = "canonical-reference/src:canonical-reference"
    environment["PYTHONUTF8"] = "1"
    environment["SOURCE_DATE_EPOCH"] = "0"
    environment["RUFF_NO_CACHE"] = "1"
    environment["MYPY_CACHE_DIR"] = "build/quality/mypy-cache"
    environment["TZ"] = "UTC"
    return environment


# Given as the comparison reference, the release run's duplication gate checks the whole snapshot
# before the push instead of a delta. No real reference starts with "-".
PRE_PUSH = "--pre-push"


def is_dotnet_test(argv: Sequence[str]) -> bool:
    """Whether a command is `dotnet test`, the executable possibly given as a resolved path."""
    return any(Path(name).name == "dotnet" and after == "test" for name, after in pairwise(argv))


def timed_test_command(command: Sequence[str]) -> tuple[str, ...]:
    """A registered test command with the options that print each test's time, as launched.

    Only what the log prints changes: pytest lists its 20 slowest tests, dotnet test lists every
    test with its time. The registry, the zero-test judgement and the reuse comparisons keep
    reading the registered command. Other runners already print times (CTest, Julia test sets,
    Mojo summaries) or cannot cheaply (cargo's per-test time needs a nightly flag).
    """
    argv = tuple(command)
    if "pytest" in argv:
        position = argv.index("pytest") + 1
        return (*argv[:position], "--durations=20", *argv[position:])
    if is_dotnet_test(argv):
        return (*argv, "--logger", "console;verbosity=normal")
    return argv


@dataclass(frozen=True, slots=True)
class _GateLaunch:
    command: Sequence[str]
    environment: Mapping[str, str]
    log_stem: Path
    refused: str | None


def _run_gate_command(
    repository_root: Path,
    row: GateRow,
    launch: _GateLaunch,
    cancel: RunCancellation | None,
) -> Mapping[str, object]:
    if cancel is not None and cancel.cancelled:
        return {"status": "unavailable", "disposition": STOPPED_FAIL_FAST}
    cmd = launch.command
    extra: dict[str, object] = {} if launch.refused is None else {"reuse_refused": launch.refused}

    def launched(stem: Path) -> int:
        """Judge, run and record a configure with the one environment that it really gets here."""
        env = launch_environment(cmd, launch.environment, cwd=repository_root)
        run = partial(run_forwarded, cmd, cwd=repository_root, env=env, log_stem=stem)
        if row.gate != "build":
            return run()
        reused, fresh = configure_reuse.check_gate_reuse(repository_root, cmd, env, stem)
        if reused:
            extra["configuration_reused"] = True
            return 0
        code = configure_reuse.invoke_with_forget(repository_root, cmd, fresh, run)
        if fresh and code == 0:
            configure_reuse.record_if_ready(repository_root, cmd, env)
        return code

    try:
        observed, observation = integrated_gpu_authority.run_gate_row_with_recovery(
            row,
            launched,
            lambda code, stem: judged_exit(row.gate, row.argv, code, stem),
            log_stem=launch.log_stem,
            cancel=None if cancel is None else cancel.event,
        )
    except CommandCancelledError, gpu_authority.GpuWaitCancelledError:
        return {"status": "unavailable", "disposition": STOPPED_FAIL_FAST}
    finally:
        process_environment.remove_per_run_triton_cache(launch.environment.get("TRITON_CACHE_DIR"))
    importlib.import_module("kamerton_build.dotnet_stamp").after_row(repository_root, row, observed)
    if cancel is not None and cancel.last_stopped_in_flight:
        return {"observed_exit": observed, "disposition": STOPPED_FAIL_FAST}
    return {**observation, **extra}


def _ordinary_row_environment(
    repository_root: Path, row: GateRow, environment: Mapping[str, str]
) -> Mapping[str, str]:
    """Bind worktree-scoped caches (and NuGet depot for .NET rows) on ordinary gates.

    A CMake row gets the front door's closed environment: no other variable of the caller reaches
    the build, and none of them makes an unchanged tree look changed.
    """
    resolved = repository_root.resolve()
    caches = process_environment.isolated_cache_environment(resolved, create=True)
    if row.argv[:1] == ("cmake",):
        allowed = process_environment.CALLER_VARIABLES & environment.keys()
        caller = {name: environment[name] for name in allowed}
        return {**process_environment.environment(caller, root=resolved), **caches}
    if row.argv[:1] == ("dotnet",):
        return {**environment, **caches, **process_environment.dotnet_environment(resolved)}
    return {**environment, **caches}


def run_registered_gates(
    repository_root: Path,
    components: Sequence[QualityComponent],
    cargo_inputs: Mapping[str, str] | None = None,
    comparison_ref: str | None = None,
    *,
    recording: GateRecording | None = None,
) -> bool:
    # Typed lazy module surfaces preserve the existing gate/coverage import boundary.
    observations = cast(
        _TestObservations,
        importlib.import_module("kamerton_quality.coverage_evidence.coverage_observations"),
    )
    environment = _gate_environment()
    logs = recording or GateRecording(fresh_log_directory(repository_root, "gates"))
    native = importlib.import_module("kamerton_build.native_rows")
    scratch = native.rust_optimized_test_scratch(components, logs.log_directory)
    cancel = RunCancellation() if logs.fail_fast else None

    def execute(row: GateRow) -> Mapping[str, object]:
        reused, refused = (
            (None, None)
            if logs.covered is None
            else logs.covered.reuse(row, repository_root, logs.log_directory)
        )
        if reused is not None:
            return reused
        command, child = (
            observations.ordinary_test_command(
                repository_root, row.argv, coverage=False, prepare=True
            )
            if _uses_closed_test_child(row)
            else (row.argv, _ordinary_row_environment(repository_root, row, environment))
        )
        if "cargo" in row.argv:
            child = {**child, **(cargo_inputs or {})}
        if "julia" in row.argv:
            child = {**child, **shared_tools.julia_row_inputs(repository_root, row.argv)}
        if (
            scratch is not None
            and row.component.component_id == "rust_optimized"
            and row.gate == "test"
        ):
            child = {**child, "TMPDIR": scratch.as_posix()}
        if row.gate == "duplication":
            command = (
                (*command, PRE_PUSH)
                if comparison_ref == PRE_PUSH
                else (*command, "--comparison-ref", require_comparison_ref(comparison_ref))
            )
        if row.gate in {"build", "test"}:
            source = importlib.import_module("kamerton_build.adapters.rust_source_build")
            command = tuple(
                source.bound_build_argv(
                    repository_root, row.component.component_id, list(command), gate=row.gate
                )
            )
        if row.gate == "test":
            command = timed_test_command(command)
        stem = logs.log_directory / f"{row.component.component_id}.{row.gate}.{row.index}"
        return _run_gate_command(
            repository_root, row, _GateLaunch(command, child, stem, refused), cancel
        )

    scheduled = (
        tuple(
            replace(component, gates=active_component_gates(component, pre_push=True))
            if component.pre_push_gates
            else component
            for component in components
        )
        if comparison_ref == PRE_PUSH
        else components
    )
    with _fail_fast.ending_commands_on_interrupt(logs.fail_fast):
        return run_families(
            scheduled,
            execute,
            observe=logs.observe,
            fail_fast=cancel if cancel is not None else logs.fail_fast,
        )


def require_comparison_ref(value: str | None) -> str:
    if (
        not value
        or value.startswith("-")
        or any(character in value for character in ("\0", "\n", "\r"))
    ):
        raise RegistryError(
            "Missing/invalid change comparison base. Why: a single-parent default can miss "
            "earlier branch commits. Fix: pass --comparison-ref with the actual PR/branch base; "
            "HEAD^ is only for an explicitly single-commit local check. Do not invent an "
            "accepted baseline or hide earlier commits. Honest change scope is non-waivable."
        )
    return value


__all__ = [
    "APPROVED_BUDGETS",
    "COMPLEXITY_SEMANTICS",
    "REQUIRED_COMPILED_GATES",
    "REQUIRED_INTERPRETED_GATES",
    "CoveredTests",
    "GateCommands",
    "GateRecording",
    "LiteralArgv",
    "QualityComponent",
    "RegistryError",
    "SourceBudgets",
    "active_component_gates",
    "add_registry_paths",
    "add_repository",
    "approved_duplicate_tests",
    "contained_path",
    "declared_differences",
    "load_engine_ids",
    "load_json_object",
    "load_quality_components",
    "require_exact_fields",
    "require_literal_argv",
    "require_literal_commands",
    "require_string",
    "run_registered_gates",
    "run_source_tree_checks",
    "validate_quality_registry",
]
