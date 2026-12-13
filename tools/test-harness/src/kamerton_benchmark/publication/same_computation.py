"""One same-computation identity for the checked run and the timed run.

The checked run proves a route correct; the timed run measures it. Both compute these two
fields with ``same_computation`` and a timed run is refused when either differs:

- ``execution_settings_sha256`` covers every thread control the engine child can read, the
  CPU set it was launched with and the threads the engine reports for itself;
- ``tuning_choices_sha256`` covers the saved-choice files under the route's declared roots,
  or the literal ``"none"`` when the route declares no root. A compile cache such as
  ``TRITON_CACHE_DIR`` is never a root.

The tuning store and phase are machine-local settings, not route identity: route declarations
never name them. The harness passes its own values to the engine child of a route that declares
roots, and to no other, and records both in the execution settings.
"""

from __future__ import annotations

import hashlib
import os
import re
import stat
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    load_json,
    read_regular_file,
    require_array,
    require_exact_fields,
    require_integer,
    require_object,
    require_string,
    sha256_bytes,
)

EXECUTION_SETTINGS_SCHEMA = "kamerton.execution-settings/v1"
TUNING_CHOICES_SCHEMA = "kamerton.tuning-choices/v1"
ROOTS_SCHEMA = "kamerton.tuning-choice-roots/v1"
ROOTS_PATH = "benchmarks/tuning-choice-roots.json"
NO_TUNING_CHOICES = "none"
STORE_VARIABLE = "KAMERTON_TUNING_STORE"
PHASE_VARIABLE = "KAMERTON_TUNING_PHASE"
# Each machine-local tuning variable and the execution-settings field that records it.
_TUNING_SETTINGS = ((STORE_VARIABLE, "tuning_store"), (PHASE_VARIABLE, "tuning_phase"))
SAME_COMPUTATION_FIELDS = ("execution_settings_sha256", "tuning_choices_sha256")

# Every variable a threading runtime the engines link reads for its thread count or binding.
_THREAD_PREFIXES = ("OMP_", "GOMP_", "KMP_", "KOKKOS_")
_THREAD_NAMES = frozenset(
    {
        "BLIS_NUM_THREADS",
        "GOTO_NUM_THREADS",
        "JULIA_NUM_THREADS",
        "MKL_DOMAIN_NUM_THREADS",
        "MKL_DYNAMIC",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "RAYON_NUM_THREADS",
    }
)
# Julia's thread and process options; a later program argument with the same spelling only
# makes the settings stricter, never looser, because both runs must then match it too.
_THREAD_OPTIONS = ("--threads", "--gcthreads", "--procs", "-t", "-p")
# A launcher that rebinds the child after exec would make the recorded CPU set untrue.
_CPU_SET_LAUNCHERS = frozenset({"taskset", "numactl"})
# Contract: the published retained-state caps of MEAS-001 benchmark_measurement_states.
_MAXIMUM_CHOICE_FILES = 4096
_MAXIMUM_CHOICE_BYTES = 128 * 1024 * 1024
# XLA roots: only the device context and the per-fusion autotune results are choices.
_XLA_ROOTS = frozenset({"jax-autotune", "reactant-autotune"})
_XLA_CHOICE_DIRECTORY = "xla_gpu_per_fusion_autotune_cache_dir"
_ROOT_NAME = re.compile(r"[a-z0-9][a-z0-9-]*\Z")
_READ_FLAGS = os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK
_CHUNK_BYTES = 1 << 20
_SETTINGS_FIELDS = frozenset(
    {
        "schema",
        "thread_environment",
        "openblas_coretype",
        "xla_flags",
        "tuning_store",
        "tuning_phase",
        "thread_argv",
        "child_affinity",
        "engine_reported_threads",
    }
)
_ROUTE_KEY = ("engine_id", "backend_id", "provider_id", "device_id")
_RECORD_FIELDS = frozenset(
    {
        "execution_settings",
        "execution_settings_sha256",
        "tuning_choices",
        "tuning_choices_sha256",
    }
)


def same_computation(
    environment: Mapping[str, str],
    argv: Sequence[str],
    child_affinity: Sequence[int],
    engine_reported_threads: JsonObject | None,
    roots: Sequence[str],
) -> JsonObject:
    """Return both fields and the objects they digest, from one launch's actual inputs."""
    settings = execution_settings(environment, argv, child_affinity, engine_reported_threads)
    choices = tuning_choices(roots, environment)
    return {
        "execution_settings": settings,
        "execution_settings_sha256": _digest(settings),
        "tuning_choices": choices,
        "tuning_choices_sha256": _digest(choices),
    }


def execution_settings(
    environment: Mapping[str, str],
    argv: Sequence[str],
    child_affinity: Sequence[int],
    engine_reported_threads: JsonObject | None,
) -> JsonObject:
    """Closed thread-control object; absent variables stay absent, never a guessed default."""
    cpus = sorted({require_integer(cpu, 0, (1 << 20) - 1, "CPU") for cpu in child_affinity})
    if not cpus:
        raise BenchmarkError("BENCH_SAME_COMPUTATION", "engine child CPU set is empty")
    reported: JsonValue = None
    if engine_reported_threads is not None:
        require_exact_fields(
            engine_reported_threads, frozenset({"mechanism", "threads"}), "reported threads"
        )
        reported = {
            "mechanism": require_string(engine_reported_threads["mechanism"], "mechanism"),
            "threads": require_integer(engine_reported_threads["threads"], 1, 1 << 20, "threads"),
        }
    return {
        "schema": EXECUTION_SETTINGS_SCHEMA,
        "thread_environment": {
            name: environment[name]
            for name in sorted(environment)
            if name in _THREAD_NAMES or name.startswith(_THREAD_PREFIXES)
        },
        "openblas_coretype": environment.get("OPENBLAS_CORETYPE"),
        "xla_flags": environment.get("XLA_FLAGS"),
        "tuning_store": environment.get(STORE_VARIABLE),
        "tuning_phase": environment.get(PHASE_VARIABLE),
        "thread_argv": _thread_argv(argv),
        "child_affinity": list(cpus),
        "engine_reported_threads": reported,
    }


def _thread_argv(argv: Sequence[str]) -> list[JsonValue]:
    if any(Path(argument).name in _CPU_SET_LAUNCHERS for argument in argv):
        raise BenchmarkError("BENCH_SAME_COMPUTATION", "launch prefix changes the child CPU set")
    selected: list[JsonValue] = []
    pending = False
    for argument in argv:
        if pending:
            selected.append(argument)
            pending = False
        elif argument in _THREAD_OPTIONS:
            selected.append(argument)
            pending = True
        elif any(argument.startswith(option + "=") for option in _THREAD_OPTIONS[:3]) or any(
            argument.startswith(option) and len(argument) > len(option)
            for option in _THREAD_OPTIONS[3:]
        ):
            selected.append(argument)
    if pending:
        raise BenchmarkError("BENCH_SAME_COMPUTATION", "thread option lacks its value")
    return selected


def tuning_choices(roots: Sequence[str], environment: Mapping[str, str]) -> JsonValue:
    """Manifest of saved choices under each declared root, relative to that root."""
    if not roots:
        return NO_TUNING_CHOICES
    store = tuning_store(environment)
    total_files = 0
    total_bytes = 0
    manifests: list[JsonValue] = []
    for name in roots:
        directory = store / name
        try:
            metadata = os.lstat(directory)
        except FileNotFoundError:
            manifests.append({"root": name, "status": "absent"})
            continue
        except OSError as error:
            raise BenchmarkError("BENCH_TUNING_CHOICES_ROOT", f"root {name} unreadable") from error
        if not stat.S_ISDIR(metadata.st_mode):
            raise BenchmarkError("BENCH_TUNING_CHOICES_ENTRY", f"root {name} is not a directory")
        files: list[JsonValue] = []
        for relative, path in _regular_files(directory):
            if not _holds_saved_choices(name, PurePosixPath(relative)):
                continue
            total_files += 1
            if total_files > _MAXIMUM_CHOICE_FILES:
                raise BenchmarkError("BENCH_TUNING_CHOICES_SIZE", "saved choices exceed file cap")
            byte_count, digest = _hash_file(path)
            total_bytes += byte_count
            if total_bytes > _MAXIMUM_CHOICE_BYTES:
                raise BenchmarkError("BENCH_TUNING_CHOICES_SIZE", "saved choices exceed byte cap")
            files.append({"path": relative, "byte_count": byte_count, "sha256": digest})
        manifests.append({"root": name, "status": "present", "files": files})
    return {"schema": TUNING_CHOICES_SCHEMA, "roots": manifests}


def _holds_saved_choices(root: str, relative: PurePosixPath) -> bool:
    """Whether a file under a declared root is part of the saved-choice manifest."""
    if root in _XLA_ROOTS:
        # Executable caches and observations are not selected tuning choices.
        return relative.name == "context.json" or _XLA_CHOICE_DIRECTORY in relative.parts
    return True


def engine_environment(
    declared: Mapping[str, str],
    roots: Sequence[str],
    harness: Mapping[str, str],
    *,
    fill_variables: Sequence[str] = (),
) -> dict[str, str]:
    """The engine child's environment: the declared one plus, for a route with declared roots,
    the harness's own tuning store, phase, and any untimed route fill switch.

    A declaration naming either variable is refused, because the store is a machine-local
    setting and both runs must take it from the one harness that fingerprints it.
    """
    named = sorted(name for name, _field in _TUNING_SETTINGS if name in declared)
    if named:
        raise BenchmarkError(
            "BENCH_ROUTE_ENVIRONMENT", f"route declaration names machine-local {', '.join(named)}"
        )
    if not roots:
        return dict(declared)
    forwarded = {name: harness[name] for name, _field in _TUNING_SETTINGS if name in harness}
    for name in fill_variables:
        if name in declared:
            raise BenchmarkError(
                "BENCH_ROUTE_ENVIRONMENT", f"route declaration names fill switch {name}"
            )
        if name in harness:
            forwarded[name] = harness[name]
    return {**declared, **forwarded}


def without_machine_local_settings(environment: Mapping[str, str]) -> dict[str, str]:
    """The environment with the two machine-local tuning settings left out.

    Plan preparation and runtime observation record their environment from the operator's
    shell; a store or phase set there must never become part of a route declaration, which
    the launch would then refuse.
    """
    machine_local = {name for name, _field in _TUNING_SETTINGS}
    return {name: value for name, value in environment.items() if name not in machine_local}


def recorded_engine_environment(
    declared: Mapping[str, str], settings: Mapping[str, JsonValue]
) -> dict[str, str]:
    """Rebuild the engine child's environment from the declaration and the recorded settings."""
    recorded = {
        name: require_string(settings[field], field)
        for name, field in _TUNING_SETTINGS
        if settings[field] is not None
    }
    return {**engine_environment(declared, (), {}), **recorded}


def create_declared_roots(roots: Sequence[str], environment: Mapping[str, str]) -> None:
    """Create each missing declared root as an empty owner-only directory before the first
    manifest, so a cold store is fingerprinted as present and empty, never as absent.
    """
    if not roots:
        return
    store = tuning_store(environment)
    try:
        store.mkdir(mode=0o700, parents=True, exist_ok=True)
        for name in roots:
            (store / name).mkdir(mode=0o700, exist_ok=True)
    except OSError as error:
        raise BenchmarkError("BENCH_TUNING_CHOICES_ROOT", "declared root not creatable") from error
    # Recheck after creation: a symlink placed meanwhile must not redirect the manifest.
    tuning_store(environment)
    for name in roots:
        if not stat.S_ISDIR(os.lstat(store / name).st_mode):
            raise BenchmarkError("BENCH_TUNING_CHOICES_ENTRY", f"root {name} is not a directory")


def tuning_store(environment: Mapping[str, str]) -> Path:
    """The one project store both runs name explicitly; no HOME or XDG fallback here."""
    value = environment.get(STORE_VARIABLE)
    if not value:
        raise BenchmarkError("BENCH_TUNING_CHOICES_ROOT", f"{STORE_VARIABLE} is unset")
    store = Path(value)
    if not store.is_absolute() or ".." in store.parts:
        raise BenchmarkError("BENCH_TUNING_CHOICES_ROOT", f"{STORE_VARIABLE} is not absolute")
    if any(path.is_symlink() for path in (store, *store.parents)):
        raise BenchmarkError("BENCH_TUNING_CHOICES_ROOT", "tuning store has a symlink component")
    return store


def _regular_files(directory: Path) -> list[tuple[str, Path]]:
    found: list[tuple[str, Path]] = []
    pending = [directory]
    while pending:
        current = pending.pop()
        with os.scandir(current) as entries:
            for entry in entries:
                path = Path(entry.path)
                if entry.is_symlink():
                    raise BenchmarkError("BENCH_TUNING_CHOICES_ENTRY", f"symlink {path.name}")
                if entry.is_dir(follow_symlinks=False):
                    pending.append(path)
                elif entry.is_file(follow_symlinks=False):
                    found.append((PurePosixPath(path.relative_to(directory)).as_posix(), path))
                else:
                    raise BenchmarkError("BENCH_TUNING_CHOICES_ENTRY", f"special file {path.name}")
    return sorted(found)


def _hash_file(path: Path) -> tuple[int, str]:
    try:
        descriptor = os.open(path, _READ_FLAGS)
    except OSError as error:
        raise BenchmarkError("BENCH_TUNING_CHOICES_ENTRY", f"unreadable {path.name}") from error
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise BenchmarkError("BENCH_TUNING_CHOICES_ENTRY", f"not regular {path.name}")
        digest = hashlib.sha256()
        byte_count = 0
        while chunk := os.read(descriptor, _CHUNK_BYTES):
            byte_count += len(chunk)
            if byte_count > _MAXIMUM_CHOICE_BYTES:
                raise BenchmarkError("BENCH_TUNING_CHOICES_SIZE", "one saved choice is too large")
            digest.update(chunk)
        after = os.fstat(descriptor)
        named = path.lstat()
        identity = ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")
        if any(
            getattr(before, field) != getattr(after, field)
            or getattr(before, field) != getattr(named, field)
            for field in identity
        ):
            raise BenchmarkError("BENCH_TUNING_CHOICES_CHANGED", "choice changed while hashing")
        return byte_count, digest.hexdigest()
    finally:
        os.close(descriptor)


def _matching_tuning_route(
    root: Path, execution: JsonObject
) -> tuple[JsonObject | None, JsonObject]:
    document = load_json(root / ROOTS_PATH, "tuning-choice roots", canonical=True)
    require_exact_fields(
        document, frozenset({"schema", "store_variable", "routes", "known_mechanisms"}), "roots"
    )
    if document["schema"] != ROOTS_SCHEMA or document["store_variable"] != STORE_VARIABLE:
        raise BenchmarkError("BENCH_TUNING_CHOICES_ROOT", "tuning-choice roots schema differs")
    key = {name: execution.get(name) for name in _ROUTE_KEY}
    rows = [
        require_object(value, "declared route")
        for value in require_array(document["routes"], "declared routes")
    ]
    matches = [row for row in rows if {name: row.get(name) for name in _ROUTE_KEY} == key]
    if len(matches) > 1:
        raise BenchmarkError("BENCH_TUNING_CHOICES_ROOT", "route roots are declared twice")
    if matches:
        return matches[0], key
    _refuse_undeclared_mechanism(require_array(document["known_mechanisms"], "mechanisms"), key)
    return None, key


def declared_tuning_roots(root: Path, execution: JsonObject) -> list[str]:
    """Read the route's roots from the one harness-owned declaration both runs use."""
    match, _key = _matching_tuning_route(root, execution)
    return _declared_names(match) if match is not None else []


def declared_tuning_fill_environment(root: Path, execution: JsonObject) -> dict[str, str]:
    """Read any per-route untimed tuning fill switches declared in tuning-choice-roots.json."""
    match, _key = _matching_tuning_route(root, execution)
    if match is None or "fill_environment" not in match:
        return {}
    _declared_names(match)
    return _parse_fill_environment(match["fill_environment"])


def _parse_fill_environment(value: JsonValue) -> dict[str, str]:
    mapping = require_object(value, "declared fill_environment")
    forbidden = {name for name, _field in _TUNING_SETTINGS}
    parsed: dict[str, str] = {}
    for key, raw in mapping.items():
        if not key or key in forbidden:
            raise BenchmarkError(
                "BENCH_TUNING_CHOICES_ROOT", f"invalid fill_environment variable {key!r}"
            )
        parsed[key] = require_string(raw, f"fill_environment.{key}")
    if not parsed:
        raise BenchmarkError("BENCH_TUNING_CHOICES_ROOT", "fill_environment must not be empty")
    return parsed


def _declared_names(row: JsonObject) -> list[str]:
    allowed = frozenset({*_ROUTE_KEY, "roots"}) | (
        {"fill_environment"} if "fill_environment" in row else set()
    )
    require_exact_fields(row, allowed, "declared route")
    if "fill_environment" in row:
        _parse_fill_environment(row["fill_environment"])
    names = [require_string(value, "root") for value in require_array(row["roots"], "roots")]
    if not names or len(names) != len(set(names)) or not all(map(_ROOT_NAME.match, names)):
        raise BenchmarkError("BENCH_TUNING_CHOICES_ROOT", "declared roots are malformed")
    return names


def _refuse_undeclared_mechanism(mechanisms: list[JsonValue], key: JsonObject) -> None:
    """A route whose engine keeps saved choices on this device must declare where."""
    for value in mechanisms:
        mechanism = require_object(value, "known mechanism")
        require_exact_fields(
            mechanism, frozenset({"engine_id", "device_ids", "mechanism", "source"}), "mechanism"
        )
        devices = mechanism["device_ids"]
        applies = devices == "all" or key["device_id"] in require_array(devices, "devices")
        if mechanism["engine_id"] == key["engine_id"] and applies:
            raise BenchmarkError(
                "BENCH_TUNING_CHOICES_UNDECLARED",
                f"{key['engine_id']} keeps saved choices ({mechanism['mechanism']}) "
                "without a declared root",
            )


def roots_declaration_sha256(root: Path) -> str:
    return sha256_bytes(read_regular_file(root / ROOTS_PATH))


def child_affinity(pid: int = 0) -> list[int]:
    """The CPU set a process actually has; pid 0 is the caller, inherited by its children."""
    try:
        return sorted(os.sched_getaffinity(pid))
    except OSError as error:
        raise BenchmarkError("BENCH_SAME_COMPUTATION", "CPU set is unobservable") from error


def verify_same_computation(record: JsonValue) -> JsonObject:
    """Recompute both digests from their recorded objects; a stale digest is refused."""
    document = require_object(record, "same-computation record")
    require_exact_fields(document, _RECORD_FIELDS, "same-computation record")
    settings = require_object(document["execution_settings"], "execution settings")
    require_exact_fields(settings, _SETTINGS_FIELDS, "execution settings")
    if settings["schema"] != EXECUTION_SETTINGS_SCHEMA:
        raise BenchmarkError("BENCH_SAME_COMPUTATION", "execution settings schema differs")
    choices = document["tuning_choices"]
    if choices != NO_TUNING_CHOICES and (
        require_object(choices, "tuning choices").get("schema") != TUNING_CHOICES_SCHEMA
    ):
        raise BenchmarkError("BENCH_SAME_COMPUTATION", "tuning choices schema differs")
    if (
        _digest(settings) != document["execution_settings_sha256"]
        or _digest(choices) != document["tuning_choices_sha256"]
    ):
        raise BenchmarkError("BENCH_SAME_COMPUTATION", "same-computation digest differs")
    return document


def require_same_computation(
    checked: Mapping[str, JsonValue], timed: Mapping[str, JsonValue]
) -> None:
    """Refuse any difference between the checked run's fields and the timed run's."""
    for field in SAME_COMPUTATION_FIELDS:
        if field not in checked or field not in timed:
            raise BenchmarkError("BENCH_BASELINE_BINDING", f"{field} is missing")
        if checked[field] != timed[field]:
            raise BenchmarkError("BENCH_BASELINE_BINDING", f"{field} differs")


def extract_thread_controls(record: JsonValue) -> JsonObject:
    """Validate same_computation and return its thread environment, argv, and engine report."""
    verified = verify_same_computation(record)
    settings = require_object(verified["execution_settings"], "execution settings")
    raw_env = require_object(settings["thread_environment"], "thread_environment")
    environment: dict[str, JsonValue] = {}
    for name in sorted(raw_env):
        if name not in _THREAD_NAMES and not name.startswith(_THREAD_PREFIXES):
            raise BenchmarkError(
                "BENCH_SAME_COMPUTATION",
                f"thread_environment contains non-thread variable {name!r}",
            )
        value = raw_env[name]
        if not isinstance(value, str):
            raise BenchmarkError(
                "BENCH_SAME_COMPUTATION",
                f"thread_environment[{name!r}] must be a string",
            )
        environment[name] = value
    for field, env_name in (("openblas_coretype", "OPENBLAS_CORETYPE"), ("xla_flags", "XLA_FLAGS")):
        optional = settings[field]
        if optional is not None:
            environment[env_name] = require_string(optional, field)
    argv = [
        require_string(arg, "thread_argv entry")
        for arg in require_array(settings["thread_argv"], "thread_argv")
    ]
    if _thread_argv(argv) != argv:
        raise BenchmarkError("BENCH_SAME_COMPUTATION", "thread_argv contains non-thread arguments")
    reported = settings["engine_reported_threads"]
    if reported is not None:
        reported_obj = require_object(reported, "engine_reported_threads")
        require_exact_fields(reported_obj, frozenset({"mechanism", "threads"}), "reported threads")
        require_string(reported_obj["mechanism"], "engine_reported_threads.mechanism")
        require_integer(reported_obj["threads"], 1, 1 << 20, "engine_reported_threads.threads")
    entries: list[JsonValue] = [
        {"name": name, "value": environment[name]} for name in sorted(environment)
    ]
    return {
        "environment": entries,
        "argv": list(argv),
        "engine_reported_threads": reported,
    }


def _digest(value: JsonValue) -> str:
    return sha256_bytes(canonical_json_bytes(value))


__all__ = [
    "NO_TUNING_CHOICES",
    "PHASE_VARIABLE",
    "SAME_COMPUTATION_FIELDS",
    "STORE_VARIABLE",
    "child_affinity",
    "create_declared_roots",
    "declared_tuning_fill_environment",
    "declared_tuning_roots",
    "engine_environment",
    "execution_settings",
    "extract_thread_controls",
    "recorded_engine_environment",
    "require_same_computation",
    "roots_declaration_sha256",
    "same_computation",
    "tuning_choices",
    "tuning_store",
    "verify_same_computation",
    "without_machine_local_settings",
]
