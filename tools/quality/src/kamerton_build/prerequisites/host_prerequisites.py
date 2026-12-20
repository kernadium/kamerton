"""Read-only host prerequisite resolvers shared by doctor, setup, and runtime checks."""

from __future__ import annotations

import os
import re
import shutil
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .. import rocm_environment, shared_tools
from ..adapters import dotnet_tools, rust_native_inputs
from ..version_predicates import family_predicate, match_probe_output

if TYPE_CHECKING:
    from ..registry import Registry

BROWSER_ENV_VAR = "KAMERTON_CHROMIUM_BIN"
BROWSER_CANDIDATES = ("chromium-browser", "chromium", "chrome-headless-shell", "google-chrome")
BROWSER_LAUNCH_CHECK_FLAGS = (
    "--headless", "--no-sandbox", "--disable-gpu", "--disable-dev-shm-usage",
    "--disable-background-networking", "--disable-component-update", "--disable-sync",
    "--metrics-recording-only", "--disable-breakpad", "--disable-crash-reporter",
    "--disable-client-side-phishing-detection", "--disable-default-apps", "--no-first-run",
    "--host-resolver-rules=MAP * ~NOTFOUND , EXCLUDE 127.0.0.1",
)  # fmt: skip
_RUST_HOME_COUNT = 2
_LLVM_BUNDLE_COMPONENTS = frozenset({"rust_burn", "rust_cubecl"})
_CPP_ROCM_COMPONENTS = frozenset({"cpp_hip", "cpp_kokkos"})
_PYTHON_ROCM_COMPONENTS = frozenset({"python_jax", "python_iree"})
_HIP_CLANG_SDK_FILES: tuple[tuple[str, bool], ...] = (
    ("include/hip/hip_runtime_api.h", False),
    ("lib/llvm/bin/clang++", True),
    ("lib/llvm/bin/clang-tidy", True),
)
_MOJO_BASE_SDK_FILES: tuple[tuple[str, bool], ...] = (
    ("include/hsa/hsa.h", False),
    ("include/hsa/hsa_ext_amd.h", False),
    ("lib/llvm/bin/llvm-objdump", True),
)
_MOJO_LLVM_PATTERN = re.compile(
    r"^MAX_STREAM_HASH_FILE\b.*\$\(ROCM_PATH\)/(lib/llvm/lib/libLLVM\.so[^\s\)]+)",
    re.MULTILINE,
)
_TRITON_SDK_FILES: tuple[tuple[str, bool], ...] = (
    ("include/hip/hip_runtime_api.h", False),
    ("lib/libamdhip64.so", False),
)
_PYTHON_ROCM_SDK_FILES: tuple[tuple[str, bool], ...] = (("lib/libamdhip64.so", False),)


@dataclass(frozen=True, slots=True)
class PrerequisiteProbe:
    """Host probe callbacks and environment for read-only prerequisite checks."""

    environment: Mapping[str, str]
    which: Callable[[str], str | None]
    probe: Callable[[list[str]], tuple[bool, str]]


def _resolve_existing_directory(
    candidate: Path, missing_message: str, non_dir_message: str
) -> tuple[Path | None, str | None]:
    try:
        resolved = candidate.resolve(strict=True)
    except OSError:
        return None, missing_message
    if not resolved.is_dir():
        return None, non_dir_message
    return resolved, None


def resolve_rust_home(
    environment: Mapping[str, str], variable: str, default_name: str
) -> tuple[Path | None, str | None]:
    """Resolve one Rust home: explicit env var when set, else $HOME/<default_name>."""
    if variable in environment:
        raw = environment[variable]
        if not raw:
            return None, f"{variable} is set to an empty path"
        candidate = Path(raw)
        if not candidate.is_absolute():
            return None, f"{variable} must be an absolute directory path: {raw}"
        return _resolve_existing_directory(
            candidate,
            f"{variable} directory does not exist: {raw}",
            f"{variable} is not a directory: {raw}",
        )
    home = environment.get("HOME")
    if not home:
        return None, f"{variable} is unset and HOME is unset (needed for $HOME/{default_name})"
    default_path = Path(home) / default_name
    return _resolve_existing_directory(
        default_path,
        f"Missing {variable} (default {default_path} does not exist); "
        f"install rustup or set {variable}",
        f"Default {variable} path is not a directory: {default_path}",
    )


def resolve_rust_homes(environment: Mapping[str, str]) -> tuple[dict[str, str], list[str]]:
    """Resolve CARGO_HOME and RUSTUP_HOME for ordinary setup and doctor reporting."""
    homes: dict[str, str] = {}
    errors: list[str] = []
    for key, variable, default_name in (
        ("cargo_home", "CARGO_HOME", ".cargo"),
        ("rustup_home", "RUSTUP_HOME", ".rustup"),
    ):
        resolved, error = resolve_rust_home(environment, variable, default_name)
        if resolved is not None:
            homes[key] = resolved.as_posix()
        elif error is not None:
            errors.append(error)
    return homes, errors


def ordinary_rust_homes(environment: Mapping[str, str]) -> tuple[Path, Path]:
    """Return validated (CARGO_HOME, RUSTUP_HOME) using the single shared Rust-home policy."""
    homes, errors = resolve_rust_homes(environment)
    if errors or len(homes) != _RUST_HOME_COUNT:
        raise ValueError("; ".join(errors))
    return Path(homes["cargo_home"]), Path(homes["rustup_home"])


def _locate_executable(candidate: str, which: Callable[[str], str | None]) -> str | None:
    if os.sep in candidate:
        path = Path(candidate)
        return candidate if path.is_file() and os.access(path, os.X_OK) else None
    return which(candidate)


def _probe_browser_launch(
    executable: str, probe: Callable[[list[str]], tuple[bool, str]]
) -> tuple[bool, str]:
    with tempfile.TemporaryDirectory(prefix="kamerton-browser-probe-") as profile:
        flags = [*BROWSER_LAUNCH_CHECK_FLAGS, f"--user-data-dir={profile}", "--dump-dom"]
        ok, output = probe([executable, *flags, "about:blank"])
    lower = output.lower()
    if not ok:
        return False, output
    if "<html" not in lower or "</html>" not in lower:
        return False, f"headless launch did not render HTML DOM: {output}"
    return True, output


def probe_browser_launch(
    executable: str, probe: Callable[[list[str]], tuple[bool, str]]
) -> tuple[bool, str]:
    """Run the isolated headless DOM launch probe for one browser executable."""
    return _probe_browser_launch(executable, probe)


def _resolve_configured_browser(
    raw: str,
    which: Callable[[str], str | None],
    probe: Callable[[list[str]], tuple[bool, str]],
    *,
    required: str | None = None,
) -> tuple[str | None, str]:
    configured = raw.strip()
    if not configured:
        return None, f"{BROWSER_ENV_VAR} is set to an empty path."
    located = _locate_executable(configured, which)
    if located is None:
        return None, f"{BROWSER_ENV_VAR} does not name an executable: {configured}"
    ok, observed = probe([located, "--version"])
    if not ok or not observed:
        return None, f"{BROWSER_ENV_VAR} ({located}) failed --version: {observed}"
    if not _version_matches(required, observed):
        return None, f"{BROWSER_ENV_VAR} ({located}) version {observed!r} is below {required}"
    launched, detail = _probe_browser_launch(located, probe)
    if not launched:
        return None, f"{BROWSER_ENV_VAR} ({located}) failed headless launch: {detail}"
    return located, observed


def _version_matches(required: str | None, observed: str) -> bool:
    return required is None or match_probe_output(required, observed)[0]


def resolve_browser_executable(
    environment: Mapping[str, str],
    *,
    which: Callable[[str], str | None] = shutil.which,
    probe: Callable[[list[str]], tuple[bool, str]],
    required: str | None = None,
) -> tuple[str | None, str]:
    """Find a working headless Chromium/Chrome executable via KAMERTON_CHROMIUM_BIN or order."""
    if BROWSER_ENV_VAR in environment:
        return _resolve_configured_browser(
            environment[BROWSER_ENV_VAR], which, probe, required=required
        )
    failures: list[str] = []
    for candidate in BROWSER_CANDIDATES:
        if which(candidate) is None:
            continue
        ok, observed = probe([candidate, "--version"])
        if not ok or not observed:
            failures.append(f"{candidate} ({observed or 'non-zero exit'})")
            continue
        if not _version_matches(required, observed):
            failures.append(f"{candidate} ({observed} is below {required})")
            continue
        launched, detail = _probe_browser_launch(candidate, probe)
        if not launched:
            failures.append(f"{candidate} (headless launch failed: {detail or 'non-zero exit'})")
            continue
        return candidate, observed
    if failures:
        return (
            None,
            "No working headless Chromium or Chrome found; skipped failing candidates: "
            + "; ".join(failures),
        )
    names = ", ".join(BROWSER_CANDIDATES)
    return (
        None,
        f"Missing browser ({names}); install a working headless Chromium or Chrome or set "
        f"{BROWSER_ENV_VAR}.",
    )


def browser_row_inputs(environment: Mapping[str, str]) -> dict[str, str]:
    """Scoped environment overrides forwarded only to check-browser.mjs rows."""
    if (browser := environment.get(BROWSER_ENV_VAR)) is not None:
        return {BROWSER_ENV_VAR: browser}
    return {}


def _require_sdk_files(
    rocm_root: Path,
    label: str,
    required_files: Sequence[tuple[str, bool]],
    *,
    hint: str = "",
) -> list[str]:
    missing: list[str] = []
    for relative, need_exec in required_files:
        try:
            resolved = (rocm_root / relative).resolve(strict=True)
        except OSError:
            missing.append(f"ROCm SDK at {rocm_root} lacks {relative} for {label}{hint}")
            continue
        if not resolved.is_relative_to(rocm_root) or not resolved.is_file():
            missing.append(f"ROCm SDK at {rocm_root} has invalid {relative} for {label}{hint}")
        elif need_exec and not os.access(resolved, os.X_OK):
            missing.append(
                f"ROCm SDK at {rocm_root} has non-executable {relative} for {label}{hint}"
            )
    return missing


def _resolve_mojo_rocm_root(host: PrerequisiteProbe) -> tuple[Path | None, str | None]:
    """Match src/mojo/Makefile: explicit ROCM_PATH, else hipconfig --rocmpath (no fallback)."""
    if "ROCM_PATH" in host.environment:
        try:
            return rocm_environment.select_rocm_root(host.environment), None
        except ValueError as error:
            return None, str(error)
    if host.which("hipconfig") is None:
        return None, "ROCM_PATH is unset and hipconfig was not found on PATH"
    ok, output = host.probe(["hipconfig", "--rocmpath"])
    candidate_text = output.strip()
    if not ok or not candidate_text or not Path(candidate_text).is_absolute():
        return None, f"ROCM_PATH is unset and hipconfig --rocmpath failed: {output or 'empty'}"
    return _resolve_existing_directory(
        Path(candidate_text),
        f"hipconfig --rocmpath directory does not exist: {candidate_text}",
        f"hipconfig --rocmpath is not a directory: {candidate_text}",
    )


def _julia_bridge_tool_pins(registry: Registry) -> tuple[tuple[str, str], ...]:
    cpp_metadata = registry.configuration["families"]["cpp"]
    cmake_requirement = family_predicate(cpp_metadata["pin_format"], "cpp", registry.version("cpp"))
    ninja_requirement = str(cpp_metadata["tool_versions"]["ninja"])
    return (("cmake", cmake_requirement), ("ninja", ninja_requirement))


def _mojo_sdk_files(root: Path) -> tuple[tuple[str, bool], ...]:
    makefile = (root / "src/mojo/Makefile").read_text(encoding="utf-8")
    match = _MOJO_LLVM_PATTERN.search(makefile)
    if match is None:
        raise ValueError("src/mojo/Makefile lacks MAX_STREAM_HASH_FILE ROCm libLLVM path")
    return (*_MOJO_BASE_SDK_FILES, (match.group(1), False))


def _check_julia_bridge_tools(
    registry: Registry, family: str, host: PrerequisiteProbe
) -> tuple[list[str], list[dict[str, Any]]]:
    missing: list[str] = []
    mismatches: list[dict[str, Any]] = []
    for tool, required in _julia_bridge_tool_pins(registry):
        if host.which(tool) is None:
            missing.append(
                f"Missing {tool} (required {required} for Julia ROCm bridge; "
                "install it or pass --route cpu for CPU-only use)"
            )
            continue
        ok, observed = host.probe([tool, "--version"])
        matched, observed_version = match_probe_output(required, observed) if ok else (False, None)
        if not ok:
            missing.append(f"{tool} --version failed: {observed}")
        elif not matched:
            mismatches.append(
                {
                    "family": family,
                    "tool": tool,
                    "executable": tool,
                    "required": required,
                    "observed": observed,
                    "observed_version": observed_version,
                }
            )
    return missing, mismatches


def _check_standard_rocm_sdk(
    environment: Mapping[str, str],
    label: str,
    required_files: Sequence[tuple[str, bool]],
    *,
    hint: str = "",
) -> tuple[Path | None, list[str]]:
    try:
        rocm_root = rocm_environment.select_rocm_root(environment)
    except ValueError as error:
        return None, [f"{error}{hint}"]
    return rocm_root, _require_sdk_files(rocm_root, label, required_files, hint=hint)


def _check_mojo_rocm_sdk(root: Path, host: PrerequisiteProbe) -> tuple[Path | None, list[str]]:
    hint = " (or pass --route cpu for CPU-only use)"
    rocm_root, error = _resolve_mojo_rocm_root(host)
    if rocm_root is None:
        return None, [f"{error or 'ROCm SDK is absent for Mojo'}{hint}"]
    return rocm_root, _require_sdk_files(
        rocm_root, "Mojo mixed build", _mojo_sdk_files(root), hint=hint
    )


def _check_rust_rocm_sdk(
    environment: Mapping[str, str], *, allow_cpu_hint: bool
) -> tuple[Path | None, list[str]]:
    hint = " (or pass --route cpu for Burn CPU-only)" if allow_cpu_hint else ""
    try:
        rocm_root, _llvm = rust_native_inputs.validate_rocm_and_llvm_prerequisites(environment)
    except ValueError as error:
        return None, [f"{error}{hint}"]
    return rocm_root, []


def _check_rocm_prerequisites(
    registry: Registry,
    family: str,
    component_ids: frozenset[str],
    host: PrerequisiteProbe,
) -> tuple[dict[str, Any], list[str], list[dict[str, Any]]]:
    details: dict[str, Any] = {}
    missing: list[str] = []
    mismatches: list[dict[str, Any]] = []
    env = host.environment
    cpu_hint = " (or pass --route cpu for CPU-only use)"
    python_rocm = sorted(component_ids & _PYTHON_ROCM_COMPONENTS)
    checks: list[tuple[bool, Callable[[], tuple[Path | None, list[str]]]]] = [
        (
            bool(component_ids & _CPP_ROCM_COMPONENTS),
            lambda: _check_standard_rocm_sdk(env, "C++ ROCm build", _HIP_CLANG_SDK_FILES),
        ),
        (
            "julia" in component_ids,
            lambda: _check_standard_rocm_sdk(
                env, "Julia ROCm bridge", _HIP_CLANG_SDK_FILES, hint=cpu_hint
            ),
        ),
        ("mojo" in component_ids, lambda: _check_mojo_rocm_sdk(registry.root, host)),
        (
            bool(component_ids & _LLVM_BUNDLE_COMPONENTS),
            lambda: _check_rust_rocm_sdk(env, allow_cpu_hint="rust_burn" in component_ids),
        ),
        (
            "python_triton" in component_ids,
            lambda: _check_standard_rocm_sdk(env, "Python Triton ROCm route", _TRITON_SDK_FILES),
        ),
        (
            bool(python_rocm),
            lambda: _check_standard_rocm_sdk(
                env,
                f"{', '.join(python_rocm)} ROCm route",
                _PYTHON_ROCM_SDK_FILES,
                hint=cpu_hint,
            ),
        ),
    ]
    for active, check in checks:
        if not active:
            continue
        rocm_root, errors = check()
        if rocm_root is not None:
            details["rocm_root"] = rocm_root.as_posix()
        missing.extend(errors)
    if "julia" in component_ids:
        julia_missing, julia_mismatches = _check_julia_bridge_tools(registry, family, host)
        missing.extend(julia_missing)
        mismatches.extend(julia_mismatches)
    return details, missing, mismatches


def inspect_family_prerequisites(
    registry: Registry,
    family: str,
    selected: Sequence[Mapping[str, Any]],
    *,
    route: str | None,
    host: PrerequisiteProbe,
) -> tuple[dict[str, Any], list[str], list[dict[str, Any]]]:
    """Check non-version-table host prerequisites for the selected family and route."""
    root = registry.root
    details: dict[str, Any] = {}
    missing: list[str] = []
    mismatches: list[dict[str, Any]] = []
    component_ids = frozenset(str(row["component_id"]) for row in selected)
    if family == "rust":
        homes, rust_errors = resolve_rust_homes(host.environment)
        details["rust_homes"] = homes
        missing.extend(rust_errors)
    if family == "dotnet":
        csharpier, csharpier_errors = dotnet_tools.inspect_offline_packages(
            root, shared_tools.SHARED_TOOLS_ROOT
        )
        details["csharpier_packages"] = csharpier
        missing.extend(csharpier_errors)
    if route != "cpu":
        rocm_details, rocm_missing, rocm_mismatches = _check_rocm_prerequisites(
            registry, family, component_ids, host
        )
        details.update(rocm_details)
        missing.extend(rocm_missing)
        mismatches.extend(rocm_mismatches)
    return details, missing, mismatches
