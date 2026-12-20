"""Distinct caller-verification and closed native-command environments."""

from __future__ import annotations

import json
import os
import shlex
import shutil
import stat
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from .registry import BuildError, contained

DEVICE_VISIBILITY_VARIABLES = (
    "HIP_VISIBLE_DEVICES",
    "ROCR_VISIBLE_DEVICES",
    "CUDA_VISIBLE_DEVICES",
)

OFFLINE = {
    "CARGO_NET_OFFLINE": "true",
    "JULIA_PKG_OFFLINE": "true",
    "PIP_NO_INDEX": "1",
    "PIP_DISABLE_PIP_VERSION_CHECK": "1",
    "RUSTUP_AUTO_INSTALL": "0",
    "PYTHONNOUSERSITE": "1",
    "PYTHONDONTWRITEBYTECODE": "1",
    "LC_ALL": "C.UTF-8",
    "PYTEST_ADDOPTS": "",
    "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
    "PYTHONHASHSEED": "0",
    "PYTHONIOENCODING": "utf-8",
    "PYTHONUTF8": "1",
    "SOURCE_DATE_EPOCH": "0",
    "TZ": "UTC",
    "PYTHONPATH": (
        "canonical-reference/src:canonical-reference:tools/quality/src:tools/test-harness/src"
    ),
}
# The Mojo SDK and MAX send no usage reports from a native build, test or check: each has its
# own switch, and both are set whatever the caller's shell says.
TELEMETRY_OFF = {
    "MODULAR_TELEMETRY_ENABLED": "false",
    "MAX_SERVE_DISABLE_TELEMETRY": "1",
}
ANSWERS_ROOT_VARIABLE = "KAMERTON_ANSWERS_ROOT"
CALLER_VARIABLES = frozenset(
    {
        "PATH",
        "HOME",
        "USER",
        "LOGNAME",
        "TMPDIR",
        "CARGO_HOME",
        "RUSTUP_HOME",
        "KAMERTON_LLVM_DATA_HOME",
        "KAMERTON_LLVM_BUNDLE_CACHE",
        "XDG_DATA_HOME",
        "XDG_CACHE_HOME",
        "KAMERTON_SHARED_TOOLS_ROOT",
        ANSWERS_ROOT_VARIABLE,
        "ROCM_PATH",
        # A native adapter re-enters this executor for compiler and runtime children.
        # Dropping an empty visibility value would expose every device again.
        *DEVICE_VISIBILITY_VARIABLES,
        # CMake finds Kokkos and Kokkos Kernels through their standard package variables.
        "Kokkos_ROOT",
        "KokkosKernels_ROOT",
        "KAMERTON_CANONICAL_PYTHON",
        # The .NET and ONNX Runtime off-switches that the container image sets pass through
        # (the workload-update notice is set below for every native child, so it is not carried).
        "DOTNET_CLI_TELEMETRY_OPTOUT",
        "DOTNET_SDK_VULNERABILITY_CHECK_DISABLE",
        "ORT_DISABLE_TELEMETRY",
        "JULIA_PKG_SERVER",
        "KAMERTON_SOURCE_COMMIT",
        "KAMERTON_SOURCE_TREE",
        # Saved-tuning routes: the harness binds the store and phase into same-computation
        # evidence (benchmarks/tuning-choice-roots.json); without them every such route refuses.
        "KAMERTON_TUNING_STORE",
        "KAMERTON_TUNING_PHASE",
        # The re-entered quality host keeps the caller's lane and memory reserve settings.
        "KAMERTON_SIDE_BY_SIDE_COMMANDS",
        "KAMERTON_MEMORY_RESERVE_MIB",
        "KAMERTON_LANES_LOCK",
    }
)
SETUP_VARIABLES = frozenset(
    {
        "HTTPS_PROXY",
        "HTTP_PROXY",
        "NO_PROXY",
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
        "https_proxy",
        "http_proxy",
        "no_proxy",
    }
)


# The GPU authority's settings reach only the re-entered quality host, never a native command
# or a recorded benchmark environment.
GPU_AUTHORITY_VARIABLES = frozenset(
    {"KAMERTON_GPU_AUTHORITY", "KAMERTON_GPU_AUTHORITY_LOG", "KAMERTON_GPU_MAX_SLOTS"}
)
SUPERVISOR_PARENT_PID_ENV = "KAMERTON_SUPERVISOR_PARENT_PID"
# Run by `python -c`: makes the quality and harness sources importable, whatever the environment.
SUPERVISOR_BOOTSTRAP = (
    "import os, sys; sys.path[:0] = sys.argv[1].split(os.pathsep); "
    "from kamerton_quality.command_supervisor import main; "
    "raise SystemExit(main(sys.argv[2:]))"
)


def caller_environment(allowed: frozenset[str] = CALLER_VARIABLES) -> dict[str, str]:
    return {name: value for name, value in os.environ.items() if name in allowed}


def optional_answers_root(
    runner_environment: Mapping[str, str],
    *,
    error_type: Callable[[str], Exception] = ValueError,
) -> dict[str, str]:
    """Forward an explicit canonical answers root into a closed child environment."""
    folded = ANSWERS_ROOT_VARIABLE.casefold()
    matches = [
        (name, value) for name, value in runner_environment.items() if name.casefold() == folded
    ]
    if not matches:
        return {}
    if len(matches) != 1 or matches[0][0] != ANSWERS_ROOT_VARIABLE:
        raise error_type(f"{ANSWERS_ROOT_VARIABLE} must be spelled canonically and appear once")
    raw = matches[0][1]
    candidate = Path(raw)
    if not raw or not candidate.is_absolute():
        raise error_type(f"{ANSWERS_ROOT_VARIABLE} must name an absolute answer directory")
    try:
        resolved = candidate.resolve(strict=True)
    except OSError as error:
        raise error_type(f"{ANSWERS_ROOT_VARIABLE} is absent or unreadable") from error
    if candidate.is_symlink() or resolved != candidate or not candidate.is_dir():
        raise error_type(f"{ANSWERS_ROOT_VARIABLE} must be a canonical directory without symlinks")
    return {ANSWERS_ROOT_VARIABLE: resolved.as_posix()}


_ENV_STEP_FLAGS = frozenset({"-u", "--unset", "-C", "--chdir", "-S", "--split-string"})
_SHORT_SPLIT_PREFIX_LEN = 2


@dataclass(frozen=True, slots=True)
class EnvPrefix:
    """Parsed leading `env` wrapper(s), including `-u`, inline `K=V`, and `-S` split strings."""

    unset: frozenset[str]
    assignments: Mapping[str, str]
    command: tuple[str, ...]


def _split_env_string(text: str) -> list[str]:
    try:
        return shlex.split(text)
    except ValueError:
        return text.split()


def _is_split_option(token: str) -> bool:
    return (
        token in {"-S", "--split-string"}
        or token.startswith("--split-string=")
        or (token.startswith("-S") and len(token) > _SHORT_SPLIT_PREFIX_LEN)
    )


def _expand_env_tokens(tokens: list[str], index: int) -> list[str]:
    token = tokens[index]
    if token in {"-S", "--split-string"} and index + 1 < len(tokens):
        return _split_env_string(tokens[index + 1]) + tokens[index + 2 :]
    if token.startswith("--split-string="):
        return _split_env_string(token.split("=", 1)[1]) + tokens[index + 1 :]
    if token.startswith("-S") and len(token) > _SHORT_SPLIT_PREFIX_LEN:
        return _split_env_string(token[_SHORT_SPLIT_PREFIX_LEN:]) + tokens[index + 1 :]
    return tokens[index:]


def parse_env_prefix(argv: Sequence[str]) -> EnvPrefix:
    """Parse leading `env` invocations (including `-S`) without losing unsets or assignments."""
    unset: set[str] = set()
    assignments: dict[str, str] = {}
    tokens = list(argv)
    while tokens and Path(tokens[0]).name == "env":
        tokens = tokens[1:]
        options_ended = False
        index = 0
        while index < len(tokens):
            token = tokens[index]
            if not options_ended and _is_split_option(token):
                tokens = _expand_env_tokens(tokens, index)
                index = 0
                continue
            if not options_ended and token == "--":
                options_ended = True
                index += 1
                continue
            if not options_ended and token in _ENV_STEP_FLAGS and index + 1 < len(tokens):
                if token in {"-u", "--unset"}:
                    unset.add(tokens[index + 1])
                    assignments.pop(tokens[index + 1], None)
                index += 2
                continue
            if not options_ended and token.startswith("--unset="):
                name = token.split("=", 1)[1]
                unset.add(name)
                assignments.pop(name, None)
                index += 1
                continue
            if not options_ended and token.startswith("-"):
                index += 1
                continue
            if "=" in token and not token.startswith("="):
                options_ended = True
                name, value = token.split("=", 1)
                assignments[name] = value
                unset.discard(name)
                index += 1
                continue
            break
        tokens = tokens[index:]
    return EnvPrefix(frozenset(unset), assignments, tuple(tokens))


def _env_option_step(argument: str, constrained: bool) -> tuple[int, bool]:
    """Return (tokens_consumed, options_ended) for a leading env option, or (-1, False)."""
    if argument in {"-u", "--unset", "-C", "--chdir"}:
        return 2, False
    if argument in {"-i", "--ignore-environment", "-"} or argument.startswith(
        ("--unset=", "--chdir=")
    ):
        return 1, False
    if argument == "--":
        return 1, True
    if constrained:
        raise BuildError("Cannot preserve device visibility through this env option.", 2)
    return -1, False


def _scan_env_layer(
    command: list[str], start: int, constrained: bool
) -> tuple[int, dict[str, str]]:
    """Scan one env prefix from its first argument and return (executable_index, explicit_vars)."""
    position = start
    options_ended = False
    explicit: dict[str, str] = {}
    while position < len(command):
        argument = command[position]
        if not options_ended and argument.startswith("-"):
            step, options_ended = _env_option_step(argument, constrained)
            if step < 0:
                return -1, {}
            position += step
        elif "=" in argument:
            options_ended = True
            name, value = argument.split("=", 1)
            if name in DEVICE_VISIBILITY_VARIABLES:
                explicit[name] = value
            position += 1
        else:
            break
    if position >= len(command):
        if constrained or explicit:
            raise BuildError("A device-constrained env command must name an executable.", 2)
        return -1, {}
    return position, explicit


def preserve_device_visibility(argv: list[str], child: Mapping[str, str]) -> list[str]:
    """Reapply a device boundary after literal env cleanup, including nested prefixes.

    Native Python commands unset tuning variables with env. That cleanup must not undo the
    check's hidden devices or a parent's restricted device set, while explicit empty-string
    hides stay hidden through nested env layers even when the parent was unset. Unknown env
    options refuse once a device constraint applies; ordinary commands are unchanged.
    """
    effective = {name: child[name] for name in DEVICE_VISIBILITY_VARIABLES if name in child}
    command = list(argv)
    position = 0
    while position < len(command) and Path(command[position]).name == "env":
        next_position, explicit = _scan_env_layer(command, position + 1, bool(effective))
        if next_position < 0:
            return command
        insert: list[str] = []
        for name in DEVICE_VISIBILITY_VARIABLES:
            if explicit.get(name) == "":
                effective[name] = ""
            elif name in effective:
                insert.append(f"{name}={effective[name]}")
        command[next_position:next_position] = insert
        position = next_position + len(insert)
    return command


# One repository-local NuGet global-packages folder shared by setup, ordinary .NET commands,
# and COV-001 coverage (whose closed discovery query resolves DOTNET_CLI_HOME/.nuget/packages
# under build/coverage/dotnet/home without injecting NUGET_PACKAGES).
DOTNET_CLI_HOME = "build/setup/dotnet/home"
DOTNET_PACKAGES = "build/coverage/dotnet/home/.nuget/packages"
WORKTREE_CACHE_HOME = "build/cache/xdg"
TRITON_CACHE_PARENT = "build/coverage/python_triton"
TRITON_CACHE_RELATIVE = f"{TRITON_CACHE_PARENT}/triton-cache"


def isolated_cache_environment(
    root: Path,
    *,
    slot: int | str | None = None,
    create: bool = True,
) -> dict[str, str]:
    """Worktree-scoped (and optional GPU-slot-scoped) XDG and ROCm COMGR cache paths."""
    effective_slot = os.environ.get("KAMERTON_GPU_SLOT") if slot is None else str(slot)
    relative = WORKTREE_CACHE_HOME
    if effective_slot is not None and effective_slot.isdecimal() and int(effective_slot) >= 1:
        relative = f"{WORKTREE_CACHE_HOME}/slot-{int(effective_slot)}"
    xdg_cache = contained(root, relative)
    comgr_cache = xdg_cache / "comgr"
    if create:
        comgr_cache.mkdir(parents=True, exist_ok=True)
    return {
        "XDG_CACHE_HOME": str(xdg_cache),
        "AMD_COMGR_CACHE_DIR": str(comgr_cache),
    }


def slot_cache_environment(
    env: Mapping[str, str],
    *,
    slot: int | None,
    root: Path | None = None,
) -> dict[str, str]:
    """Ensure a GPU-bound child uses a worktree/slot-isolated XDG and AMD COMGR cache."""
    xdg = env.get("XDG_CACHE_HOME")
    if xdg is None:
        return {} if root is None else isolated_cache_environment(root, slot=slot, create=True)
    xdg_path = Path(xdg)
    suffix = f"/{WORKTREE_CACHE_HOME}"
    base: Path | None = None
    if xdg_path.as_posix().endswith(suffix):
        base = xdg_path
    elif xdg_path.name.startswith("slot-") and xdg_path.parent.as_posix().endswith(suffix):
        base = xdg_path.parent
    if base is not None:
        target_xdg = base if slot is None else base / f"slot-{slot}"
        target_comgr = target_xdg / "comgr"
        target_comgr.mkdir(parents=True, exist_ok=True)
        return {"XDG_CACHE_HOME": str(target_xdg), "AMD_COMGR_CACHE_DIR": str(target_comgr)}
    if (
        "AMD_COMGR_CACHE_DIR" not in env
        and root is not None
        and xdg_path.is_relative_to(root.resolve())
    ):
        target_comgr = xdg_path / "comgr"
        target_comgr.mkdir(parents=True, exist_ok=True)
        return {"AMD_COMGR_CACHE_DIR": str(target_comgr)}
    return {}


def prepare_per_run_triton_cache(root: Path, argv: list[str]) -> tuple[list[str], Path | None]:
    """Rewrite static TRITON_CACHE_DIR to a unique empty per-invocation cache directory."""
    marker = f"TRITON_CACHE_DIR={TRITON_CACHE_RELATIVE}"
    if marker not in argv:
        return argv, None
    parent = contained(root, TRITON_CACHE_PARENT)
    parent.mkdir(parents=True, exist_ok=True)
    run_cache = Path(tempfile.mkdtemp(prefix="triton-cache-", dir=parent)).resolve(strict=True)
    rewritten = [
        f"TRITON_CACHE_DIR={run_cache.as_posix()}" if token == marker else token for token in argv
    ]
    return rewritten, run_cache


def prepare_native_launch(
    root: Path, argv: list[str], child: Mapping[str, str]
) -> tuple[list[str], Path | None]:
    """Ensure COMGR cache exists, allocate any per-run Triton cache, and preserve visibility."""
    if comgr := child.get("AMD_COMGR_CACHE_DIR"):
        Path(comgr).mkdir(parents=True, exist_ok=True)
    rewritten, triton_cache = prepare_per_run_triton_cache(root, argv)
    return preserve_device_visibility(rewritten, child), triton_cache


def remove_per_run_triton_cache(value: str | Path | None) -> None:
    """Remove one per-invocation Triton cache directory created for a single run."""
    if value is not None and Path(value).name.startswith("triton-cache-"):
        shutil.rmtree(value, ignore_errors=True)


def dotnet_environment(root: Path) -> dict[str, str]:
    """Repository-local .NET CLI home and shared NuGet package folder for ordinary commands."""
    return {
        "DOTNET_CLI_HOME": str(contained(root, DOTNET_CLI_HOME)),
        "NUGET_PACKAGES": str(contained(root, DOTNET_PACKAGES)),
        "DOTNET_CLI_WORKLOAD_UPDATE_NOTIFY_DISABLE": "true",
        "DOTNET_SKIP_FIRST_TIME_EXPERIENCE": "1",
    }


def environment(
    caller: Mapping[str, str], *, setup: bool = False, root: Path | None = None
) -> dict[str, str]:
    child = dict(caller)
    child.update(OFFLINE)
    child.update(TELEMETRY_OFF)
    if root is not None:
        # Forced with a root: `execution.run_command` always passes the repository root, so every
        # child it starts has these values whatever the caller's environment holds.
        child.update(dotnet_environment(root))
    if setup:
        child.update({name: value for name, value in os.environ.items() if name in SETUP_VARIABLES})
        for name in ("CARGO_NET_OFFLINE", "JULIA_PKG_OFFLINE", "PIP_NO_INDEX"):
            child.pop(name, None)
    return child


def verification_environment() -> dict[str, str]:
    """Match Make's caller boundary; the verifier must see, not sanitize, caller overrides.

    Only existing Python import/isolation controls are owned here. The integrated verifier
    authenticates the original remaining environment and owns its closed native children.
    """
    controls = ("PYTHONPATH", "PYTHONNOUSERSITE", "PYTHONDONTWRITEBYTECODE")
    return {**os.environ, **{name: OFFLINE[name] for name in controls}}


# NUMERICS-001's pinned generation profile: the canonical reference computes an answer only in a
# process that carries exactly these controls, set to the given value or left unset (null).
NUMERICS_DECISION = "spec/decisions/NUMERICS-001.json"


def pinned_generation_controls(root: Path) -> dict[str, str | None]:
    """The pinned controls as NUMERICS-001 states them, read from the decision itself."""
    try:
        decision = json.loads(contained(root, NUMERICS_DECISION).read_bytes())
        controls = decision["normative_value"]["pinned_generation_profile"]["controls"]
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise BuildError(
            f"{NUMERICS_DECISION} has no readable pinned generation controls."
        ) from error
    if not isinstance(controls, dict) or not all(
        isinstance(name, str) and (value is None or isinstance(value, str))
        for name, value in controls.items()
    ):
        raise BuildError(f"{NUMERICS_DECISION} pinned generation controls are malformed.")
    return controls


def with_pinned_generation_controls(child: Mapping[str, str], root: Path) -> dict[str, str]:
    """The child environment with NUMERICS-001's pinned controls set, and the null ones removed."""
    result = dict(child)
    for name, value in pinned_generation_controls(root).items():
        if value is None:
            result.pop(name, None)
        else:
            result[name] = value
    return result


def repository_directory(workspace: Path, relative: str, error_type: type[ValueError]) -> Path:
    """Create and authenticate one symlink-free subdirectory strictly inside ``workspace``."""
    candidate = workspace / relative
    if candidate.is_symlink() or (candidate.exists() and not candidate.is_dir()):
        raise error_type(f"repository path is unsafe: {relative}")
    candidate.mkdir(parents=True, exist_ok=True)
    resolved = candidate.resolve(strict=True)
    if resolved != candidate or workspace not in resolved.parents:
        raise error_type(f"repository path escapes: {relative}")
    return resolved


def resolved_executable(candidate: str | None, label: str, error_type: type[ValueError]) -> Path:
    """Resolve an absolute regular executable path or raise ``error_type``."""
    if candidate is None:
        raise error_type(f"{label} is absent from runner PATH")
    path = Path(candidate)
    try:
        resolved = path.resolve(strict=True)
        mode = resolved.stat().st_mode
    except OSError as error:
        raise error_type(f"{label} cannot be resolved") from error
    if (
        not path.is_absolute()
        or resolved.is_symlink()
        or not stat.S_ISREG(mode)
        or mode & 0o111 == 0
    ):
        raise error_type(f"{label} is not an absolute executable")
    return resolved


def resolve_executable_host(name: str, runner_environment: Mapping[str, str]) -> Path:
    """Resolve an executable on runner_environment PATH with strict realpath validation."""
    runner_path = runner_environment.get("PATH")
    candidate = None if runner_path is None else shutil.which(name, path=runner_path)
    if candidate is None:
        raise FileNotFoundError(f"{name} is absent from runner PATH")
    try:
        path = Path(candidate).resolve(strict=True)
        mode = path.stat().st_mode
    except OSError as error:
        raise OSError(f"{name} host cannot be resolved") from error
    if not path.is_absolute() or not stat.S_ISREG(mode):
        raise OSError(f"{name} host is not an absolute regular file")
    return path
