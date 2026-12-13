"""Public-protocol Julia producer facts alongside its shipping launcher and observed runtime."""

from __future__ import annotations

import shutil
import tomllib
from dataclasses import dataclass
from pathlib import Path

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    load_json,
    read_regular_file,
    require_array,
    require_exact_fields,
    require_object,
    require_sha256,
    require_string,
    sha256_bytes,
    validate_relative_path,
)
from ..supervision.shell_launch import SHELL_HEADER
from .routes import (
    _ENGINES,
    _ROUTES,
    ShippingRoute,
    _shipping_route,
    admitted_julia_route,
    reported_blas_setting,
    reports_blas_setting,
    require_blas_launch_pin,
    runs_on_host_cpu,
)
from .runtime_identity import RuntimeQuery, capture_launch_host, verify_runtime_locks
from .source_binding import SOURCE_FIELDS

__all__ = [
    "ShippingRoute",
    "reported_blas_setting",
    "reports_blas_setting",
    "require_blas_launch_pin",
    "runs_on_host_cpu",
]

_REACTANT_LOCK = "src/julia/Kamerton/environments/reactant/Manifest.toml"


@dataclass(frozen=True, slots=True)
class RegisteredLauncher:
    artifact: str
    template: str

    @classmethod
    def read(cls, root: Path, engine_id: str) -> RegisteredLauncher:
        layout = load_json(root / "spec/julia-package-layout.json", "Julia layout")
        rows = [
            require_object(value, "engine") for value in require_array(layout["engines"], "engines")
        ]
        selected = [row for row in rows if row["engine_id"] == engine_id]
        if len(selected) != 1:
            raise BenchmarkError(
                "BENCH_RUNTIME_IDENTITY", "registered launcher is missing or ambiguous"
            )
        executable = require_object(selected[0]["executable"], "declared launcher")
        return cls(
            validate_relative_path(
                require_string(executable["build_artifact"], "launcher"), "launcher"
            ),
            validate_relative_path(
                require_string(executable["source_template"], "template"), "template"
            ),
        )


def has_registered_runtime(engine_id: str) -> bool:
    return engine_id in _ENGINES


def registered_runtime_source_paths(
    root: Path, engine: str, execution: JsonObject | None
) -> tuple[str, ...]:
    """Source-owned late-load read set, separate from the registered build tree."""
    selected = require_object(execution, "runtime source execution")
    backend = require_string(selected.get("backend_id"), "runtime backend")
    expected = frozenset(route.backend_id for route in _ROUTES if route.engine_id == engine)
    if selected.get("engine_id") != engine or backend not in expected:
        raise BenchmarkError("BENCH_RUNTIME_IDENTITY", "runtime source route differs")
    layout = load_json(root / "spec/julia-package-layout.json", "Julia runtime source layout")
    engines = require_object(layout.get("runtime_source_inputs"), "late-loaded Julia sources")
    require_exact_fields(engines, _ENGINES, "Julia runtime source engines")
    backends = require_object(engines[engine], "Julia runtime source backends")
    require_exact_fields(backends, expected, "Julia runtime source backends")
    paths = tuple(
        validate_relative_path(require_string(value, "runtime source path"), "runtime source")
        for value in require_array(backends[backend], "late-loaded Julia sources")
    )
    if not paths or list(paths) != sorted(set(paths)):
        raise BenchmarkError("BENCH_RUNTIME_IDENTITY", "runtime sources must be sorted unique")
    return paths


def require_registered_probe(query: RuntimeQuery) -> None:
    """Select shipping routes; a GPU tuple still needs its actual public observation."""
    if query.environment.get("JULIA_LOAD_PATH", "@:@stdlib") != "@:@stdlib":
        raise BenchmarkError(
            "BENCH_RUNTIME_IDENTITY",
            "conflicting JULIA_LOAD_PATH is outside the registered Julia source closure",
        )
    execution = require_object(query.execution, "registered runtime execution")
    admitted_julia_route(query.engine_id, execution)


def capture_registered_launcher(query: RuntimeQuery) -> JsonObject:
    """Execute the shipped launcher, not a manually maintained equivalent argv."""
    require_registered_probe(query)
    definition = RegisteredLauncher.read(query.root, query.engine_id)
    artifact = query.root / definition.artifact
    if query.interpreter != artifact or read_regular_file(artifact) != read_regular_file(
        query.root / definition.template
    ):
        raise BenchmarkError(
            "BENCH_RUNTIME_IDENTITY", "launch differs from the generated registered template"
        )
    execution = require_object(query.execution, "registered runtime execution")
    require_blas_launch_pin(_shipping_route(query.engine_id, execution), query.environment)
    return capture_launch_host(artifact)


@dataclass(frozen=True, slots=True)
class RegisteredLaunch:
    launcher: JsonObject
    shell: JsonObject | None

    @classmethod
    def capture(cls, query: RuntimeQuery) -> RegisteredLaunch:
        launcher = capture_registered_launcher(query)
        shell = (
            capture_launch_host(Path("/bin/sh"))
            if read_regular_file(query.interpreter).startswith(SHELL_HEADER)
            else None
        )
        return cls(launcher, shell)


def external_host(environment: dict[str, str]) -> JsonObject:
    selected = shutil.which("julia", path=environment.get("PATH", ""))
    if selected is None:
        raise BenchmarkError(
            "BENCH_RUNTIME_IDENTITY", "closed launch environment cannot resolve Julia"
        )
    return capture_launch_host(Path(selected))


def verify_registered_producer(producer: JsonObject, engine_id: str) -> None:
    require_exact_fields(
        producer,
        frozenset({"implementation", "source", "toolchain", "dependency_locks", "build_artifacts"}),
        "public producer",
    )
    implementation = require_object(producer["implementation"], "implementation")
    expected: JsonObject = {
        "projection_id": "julia",
        "family_id": "julia",
        "engine_id": "julia",
        "registered": True,
    }
    if (
        engine_id not in _ENGINES
        or implementation != expected
        or implementation["registered"] is not True
    ):
        raise BenchmarkError("BENCH_RUNTIME_IDENTITY", "Julia producer scope differs")
    build = require_object(producer["build_artifacts"], "loaded images")
    require_exact_fields(build, frozenset({"files", "absence_reason"}), "loaded image inventory")
    paths: list[str] = []
    for value in require_array(build["files"], "loaded image files"):
        row = require_object(value, "loaded image")
        require_exact_fields(row, frozenset({"path", "sha256"}), "loaded image")
        paths.append(validate_relative_path(require_string(row["path"], "image path"), "image"))
        require_sha256(row["sha256"], "image digest", error_code="BENCH_RUNTIME_IDENTITY")
    if paths != sorted(set(paths)) or (paths and build["absence_reason"] is not None):
        raise BenchmarkError("BENCH_RUNTIME_IDENTITY", "loaded image inventory differs")
    if not paths:
        require_string(build["absence_reason"], "actual in-process compilation reason")


def _manifest_packages(root: Path, manifest: str, names: tuple[str, ...]) -> list[JsonValue]:
    try:
        dependencies = tomllib.loads(read_regular_file(root / manifest).decode("utf-8"))["deps"]
    except (BenchmarkError, ValueError, UnicodeError, KeyError) as error:
        raise BenchmarkError("BENCH_RUNTIME_IDENTITY", "bound Julia Manifest is invalid") from error
    if not isinstance(dependencies, dict):
        raise BenchmarkError(
            "BENCH_RUNTIME_IDENTITY", "bound Julia Manifest has no dependency table"
        )
    packages: list[JsonValue] = []
    for name in names:
        entries = dependencies.get(name, [])
        if not isinstance(entries, list) or len(entries) != 1 or not isinstance(entries[0], dict):
            raise BenchmarkError("BENCH_RUNTIME_IDENTITY", "locked Julia package closure differs")
        packages.append(
            {
                "name": name,
                "uuid": require_string(entries[0].get("uuid"), "locked package UUID"),
                "version": require_string(entries[0].get("version"), "locked package version"),
            }
        )
    return packages


def _locked_packages(
    root: Path, producer: JsonObject, engine_id: str, execution: JsonObject
) -> list[JsonValue]:
    route = _shipping_route(engine_id, execution)
    if route not in _ROUTES:
        raise BenchmarkError(
            "BENCH_RUNTIME_IDENTITY", "requested Julia runtime route is not admitted"
        )
    locks = require_object(producer["dependency_locks"], "producer locks")
    verify_runtime_locks(root, locks)
    rows = [require_object(value, "lock") for value in require_array(locks["files"], "locks")]
    manifest = _REACTANT_LOCK
    if len(rows) != 1 or rows[0]["path"] != manifest:
        raise BenchmarkError("BENCH_RUNTIME_IDENTITY", "actual route Manifest is not bound")
    return _manifest_packages(root, manifest, ("Kamerton",))


def capture_registered_runtime(
    query: RuntimeQuery,
    producer: JsonObject,
    source: JsonObject,
    *,
    launch: RegisteredLaunch | None = None,
) -> JsonObject:
    """Source is observed by the harness, never established by an engine echo."""
    require_registered_probe(query)
    verify_registered_producer(producer, query.engine_id)
    observed = require_object(producer["source"], "snapshot source")
    if (observed.get("commit"), observed.get("tree")) != (
        source["source_commit"],
        source["source_tree"],
    ):
        raise BenchmarkError(
            "BENCH_RUNTIME_IDENTITY", "snapshot source differs from actual checkout"
        )
    execution = require_object(query.execution, "execution")
    actual_launch = RegisteredLaunch.capture(query) if launch is None else launch
    return {
        "kind": "registered_runtime",
        "engine_id": query.engine_id,
        "requested_execution": execution,
        **source,
        "launcher": actual_launch.launcher,
        "shell_interpreter": actual_launch.shell,
        "executable": external_host(query.environment),
        "packages": _locked_packages(query.root, producer, query.engine_id, execution),
        "producer": producer,
    }


def bound_shell_identity(configuration: JsonObject) -> JsonObject | None:
    identity = configuration.get("runtime_identity")
    if not isinstance(identity, dict) or identity.get("shell_interpreter") is None:
        return None
    return require_object(identity["shell_interpreter"], "registered shell interpreter")


def verify_registered_runtime_producer(identity: JsonObject, producer: JsonObject) -> None:
    verify_registered_producer(producer, require_string(identity["engine_id"], "engine"))
    source = require_object(producer["source"], "snapshot source")
    if (
        identity.get("kind") != "registered_runtime"
        or identity.get("producer") != producer
        or (identity.get("source_commit"), identity.get("source_tree"))
        != (source.get("commit"), source.get("tree"))
    ):
        raise BenchmarkError("BENCH_RUNTIME_IDENTITY", "registered runtime producer/source changed")


def verify_registered_runtime_binding(
    layout_root: Path, binding: JsonObject, identity: JsonObject
) -> None:
    engine = require_string(binding["engine_id"], "engine")

    root = Path(require_string(binding["repository_root"], "repository root"))
    launcher = require_object(identity["launcher"], "registered launcher")
    producer = require_object(identity["producer"], "public producer")
    configuration = require_object(binding["build_configuration"], "build configuration")

    verify_registered_runtime_producer(identity, producer)
    execution = require_object(binding["requested_execution"], "execution")
    required_sources = registered_runtime_source_paths(layout_root, engine, execution)
    retained_sources = {
        require_string(row["path"], "runtime input path")
        for value in require_array(binding["runtime_inputs"], "runtime inputs")
        for row in (require_object(value, "runtime input"),)
        if row.get("role") != "binary_identity"
    }
    if not set(required_sources).issubset(retained_sources):
        raise BenchmarkError("BENCH_RUNTIME_IDENTITY", "late-loaded source input is not retained")
    definition = RegisteredLauncher.read(layout_root, engine)
    if _locked_packages(layout_root, producer, engine, execution) != identity["packages"]:
        raise BenchmarkError("BENCH_RUNTIME_IDENTITY", "locked package set differs")
    template = read_regular_file(layout_root / definition.template)
    if (len(template), sha256_bytes(template)) != (launcher["byte_count"], launcher["sha256"]):
        raise BenchmarkError(
            "BENCH_RUNTIME_IDENTITY", "retained launcher differs from registered template"
        )
    for name in ("engine_id", *SOURCE_FIELDS, "requested_execution"):
        if identity.get(name) != binding[name]:
            raise BenchmarkError("BENCH_RUNTIME_IDENTITY", f"registered binding {name} differs")
    if binding["argv"] != [str(root / definition.artifact)]:
        raise BenchmarkError("BENCH_RUNTIME_IDENTITY", "registered shipping argv differs")
    if (launcher["path"], launcher["sha256"], launcher["byte_count"]) != (
        str(root / definition.artifact),
        binding["executable_sha256"],
        binding["executable_byte_count"],
    ):
        raise BenchmarkError("BENCH_RUNTIME_IDENTITY", "registered launcher identity differs")
    if configuration.get("runtime_identity") != identity:
        raise BenchmarkError("BENCH_RUNTIME_IDENTITY", "registered build runtime tuple differs")
    if binding["producer_identity_sha256"] != sha256_bytes(canonical_json_bytes(producer)):
        raise BenchmarkError("BENCH_RUNTIME_IDENTITY", "probe/timed producer digest differs")
    _verify_shipping_build(binding, definition, launcher)


def _verify_shipping_build(
    binding: JsonObject, definition: RegisteredLauncher, launcher: JsonObject
) -> None:
    """The actual build must produce this launcher under its declared ordinary environment."""
    if not require_array(binding["build_commands"], "registered build commands"):
        raise BenchmarkError("BENCH_RUNTIME_IDENTITY", "registered build commands are absent")
    outputs = [
        require_object(value, "output")
        for value in require_array(binding["build_outputs"], "outputs")
    ]
    if not any(
        row["path"] == definition.artifact
        and row["sha256"] == launcher["sha256"]
        and row["byte_count"] == launcher["byte_count"]
        for row in outputs
    ):
        raise BenchmarkError("BENCH_RUNTIME_IDENTITY", "registered launcher build output is absent")
    require_blas_launch_pin(
        _shipping_route(
            require_string(binding["engine_id"], "engine"),
            require_object(binding["requested_execution"], "execution"),
        ),
        require_object(binding["environment"], "environment"),
    )
