"""Verify CPU Containerfiles and installed container tools against live repository pins."""

from __future__ import annotations

import json
import re
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from ..version_predicates import effective_tool_versions

GOOGLE_CHROME_KEY_FPR = "EB4C1BFD4F042F6DDDCCEC917721F63BD38B4796"
REQUIRED_TELEMETRY_ENV: dict[str, str] = {
    "DOTNET_CLI_TELEMETRY_OPTOUT": "1",
    "DOTNET_SDK_VULNERABILITY_CHECK_DISABLE": "true",
    "DOTNET_CLI_WORKLOAD_UPDATE_NOTIFY_DISABLE": "true",
    "DOTNET_SKIP_FIRST_TIME_EXPERIENCE": "1",
    "ORT_DISABLE_TELEMETRY": "1",
    "MODULAR_TELEMETRY_ENABLED": "false",
    "MAX_SERVE_DISABLE_TELEMETRY": "1",
    "JULIA_PKG_SERVER": "",
}
EXPECTED_CONTAINERFILES = ("fedora-45-cpu.Containerfile", "ubuntu-24.04-cpu.Containerfile")
FORBIDDEN_ENV_KEYS = frozenset({"CARGO_HOME", "RUSTUP_HOME", "ROCM_PATH"})
_FORBIDDEN_INSTRUCTIONS = frozenset({"COPY", "ADD"})
_FORBIDDEN_CACHE_MARKERS = (".venv", "build/setup", "build/rust", "build/mojo", "build/julia")
_FORBIDDEN_ARGS = frozenset({"CHROMIUM_MIN_MAJOR"})
_FORBIDDEN_RUN_MARKERS = (
    "--mount=type=bind",
    "git clone",
    "git fetch",
    "github.com/kernadium/kamerton",
    "dotnet-install.sh",
    "sh.rustup.rs",
    "astral.sh/uv/install.sh",
    "--upgrade pip",
    "pipefail",
    "CHROMIUM_MIN_MAJOR",
    "--headless",
    "DiagnosticDataCollectionEnabled",
    '"FeedbackAllowed"',
)
_FORBIDDEN_RUN_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"uv\s+python\s+find\b[^\n]*--install-dir", "uv python find does not support --install-dir"),
)
_DISTRO_HOST_TOOLS = frozenset({"git", "java", "make", "npm", "rustup", "cc"})
_GPU_ONLY_FAMILIES = frozenset({"cpp"})
_CONTAINERS_DIR = "containers"
_REQUIRED_RUN_EXPRESSIONS: dict[str, tuple[str, ...]] = {
    "PYTHON_VERSION": (
        "https://github.com/astral-sh/uv/releases/download/${UV_VERSION}/${tarball}",
        'printf \'%s  %s\\n\' "${UV_SHA256}" "${tmpdir}/${tarball}" > "${tmpdir}/uv.sha256"',
        'sha256sum --check "${tmpdir}/uv.sha256"',
        'tar -xzf "${tmpdir}/${tarball}" -C "${tmpdir}"',
        "UV_PYTHON_INSTALL_DIR=/opt/python",
        'uv python install "${PYTHON_VERSION}"',
        'uv python find --managed-python "${PYTHON_VERSION}"',
        'test "$("$py_bin" --version)" = "Python ${PYTHON_VERSION}"',
        'ln -sf "$py_bin" "/usr/local/bin/python${PYTHON_MINOR}"',
        '"python${PYTHON_MINOR}" -m venv /opt/venvs/mojo',
        'test "$(command -v "python${PYTHON_MINOR}")" = "/usr/local/bin/python${PYTHON_MINOR}"',
        'test "$("python${PYTHON_MINOR}" --version)" = "Python ${PYTHON_VERSION}"',
    ),
    "NODE_VERSION": (
        "node-v${NODE_VERSION}-linux-x64.tar.xz",
        'test "$(node --version)" = "v${NODE_VERSION}"',
    ),
    "DOTNET_SDK_VERSION": (
        "dotnet-sdk-${DOTNET_SDK_VERSION}-linux-x64.tar.gz",
        'test "$(dotnet --version)" = "${DOTNET_SDK_VERSION}"',
        'test "$(cat /etc/dotnet/install_location)" = "/usr/local/share/dotnet"',
    ),
    "RUST_VERSION": (
        '--default-toolchain "${RUST_VERSION}"',
        'rustc "+${RUST_VERSION}" --version',
    ),
    "JULIA_VERSION": (
        'tarball="julia-${JULIA_VERSION}-linux-x86_64.tar.gz"',
        'test "$(julia --version)" = "julia version ${JULIA_VERSION}"',
    ),
    "MAX_VERSION": (
        "max==${MAX_VERSION} --hash=sha256:",
        'version("max") == sys.argv[1]',
    ),
    "MOJO_VERSION": (
        "mojo==${MOJO_VERSION} --hash=sha256:",
        'test "$(mojo --version)" = "${MOJO_BUILD_VERSION}"',
    ),
    "MBLACK_VERSION": (
        "mblack==${MBLACK_VERSION} --hash=sha256:",
        'version("mblack") == sys.argv[2]',
        '"${MBLACK_CLI_VERSION}"',
    ),
}
_REQUIRED_INTEGRITY_TOKENS = (
    "--require-hashes",
    "--no-deps",
    "sha256sum --check",
    "sha512sum --check",
    "python3 --version",
)
_LITERAL_SUBSTITUTION_PATTERNS: tuple[tuple[str, str], ...] = (
    ("PYTHON_VERSION", r"uv\s+python\s+(?:install|find)\b[^\n]*\b(\d+\.\d+\.\d+)\b"),
    ("NODE_VERSION", r"node-v(\d+\.\d+\.\d+)-linux-x64"),
    ("DOTNET_SDK_VERSION", r"dotnet-sdk-(\d+\.\d+\.\d+)-linux-x64"),
    ("RUST_VERSION", r"--default-toolchain\s+['\"]?(\d+\.\d+\.\d+)['\"]?"),
    ("JULIA_VERSION", r"julia-(\d+\.\d+\.\d+)-linux-x86_64"),
    ("MAX_VERSION", r"max==(\d+\.\d+\.\d+)"),
    ("MOJO_VERSION", r"mojo==(\d+\.\d+\.\d+)"),
    ("MBLACK_VERSION", r"mblack==(\d+\.\d+\.\d+)"),
)
_REQUIRED_DOTNET_INSTALL_LOCATION_WRITE = re.compile(
    r"printf '/usr/local/share/dotnet\\n' > /etc/dotnet/install_location(?:\s+&&|$)",
    re.MULTILINE,
)
_REQUIRED_UBUNTU_CHROME_CLEANUP = re.compile(
    r"rm -f /etc/cron\.daily/google-chrome\s+"
    r"/etc/apt/sources\.list\.d/google-chrome\*\s+"
    r"/etc/apt/trusted\.gpg\.d/google-chrome\*\s+"
    r"/etc/apt/keyrings/google-chrome\.gpg(?:\s+&&|$)",
    re.MULTILINE,
)
_FEDORA_REQUIRED_RUN_TOKENS = ("chromium-browser --version",)
_UBUNTU_REQUIRED_RUN_TOKENS = (
    "google-chrome-stable",
    "google-chrome --version",
    'gpg --batch --export "${GOOGLE_CHROME_KEY_FPR}"',
    'audit_chrome_apt.py" --pre-apt "${GOOGLE_CHROME_KEY_FPR}"',
    'audit_chrome_apt.py" --post-apt "${GOOGLE_CHROME_KEY_FPR}"',
    "Signed-By: /etc/apt/keyrings/google-chrome.gpg",
    "/etc/opt/chrome/policies/managed/kamerton-no-telemetry.json",
    '"MetricsReportingEnabled": false',
    '"UserFeedbackAllowed": false',
    "rm -f /etc/cron.daily/google-chrome",
)


@dataclass(frozen=True, slots=True)
class RepositoryToolPins:
    """Exact tool versions, browser floor, Rust components, and Rust targets from repo pins."""

    args: dict[str, str]
    browser_min_major: str
    rust_components: tuple[str, ...]
    rust_targets: tuple[str, ...]


def _require_match(pattern: str, text: str, label: str) -> str:
    match = re.search(pattern, text, re.MULTILINE)
    if match is None or not match.group(1).strip():
        raise ValueError(f"missing pinned {label}")
    return match.group(1).strip()


def _exact_predicate(predicate: str, label: str) -> str:
    if not predicate.startswith("=="):
        raise ValueError(f"expected exact {label} pin predicate, found {predicate!r}")
    return predicate.removeprefix("==").strip()


def _major_floor(predicate: str, label: str) -> str:
    match = re.fullmatch(r">=\s*(\d+)", predicate.strip())
    if match is None:
        raise ValueError(f"expected >=<major> {label} pin predicate, found {predicate!r}")
    return match.group(1)


def _extract_frontdoor_pins(quality_gates: Mapping[str, object]) -> tuple[str, str, str]:
    """Read and classify every CPU family tool pin in frontdoor.families.*.tool_versions."""
    frontdoor = quality_gates["frontdoor"]
    assert isinstance(frontdoor, dict)
    families = frontdoor["families"]
    assert isinstance(families, dict)
    node_versions: dict[str, str] = {}
    chromium_floor: str | None = None
    mblack_cli: str | None = None
    for family_id, family_doc in families.items():
        if family_id in _GPU_ONLY_FAMILIES:
            continue
        assert isinstance(family_doc, dict)
        effective = effective_tool_versions(family_doc, "cpu")
        for tool, raw_predicate in effective.requirements.items():
            predicate = raw_predicate.strip()
            if tool == "node":
                node_versions[str(family_id)] = _exact_predicate(predicate, f"{family_id}.node")
            elif tool == "chromium-browser":
                chromium_floor = _major_floor(predicate, f"{family_id}.chromium-browser")
            elif tool == "mblack":
                mblack_cli = _exact_predicate(predicate, f"{family_id}.mblack")
            elif tool not in _DISTRO_HOST_TOOLS:
                raise ValueError(
                    f"unclassified frontdoor tool pin {family_id}.{tool}={predicate!r}; "
                    "add Containerfile verification or explicit classification"
                )
    if len(set(node_versions.values())) != 1 or not {"python", "rust"}.issubset(node_versions):
        raise ValueError(f"inconsistent or missing frontdoor node pins: {node_versions!r}")
    if chromium_floor is None or mblack_cli is None:
        raise ValueError("missing required chromium-browser or mblack frontdoor pin")
    return next(iter(node_versions.values())), chromium_floor, mblack_cli


def _extract_mblack_package_version(mojo_gates_text: str) -> str:
    """Extract the pinned mblack package version strictly from verify-mojo-format-toolchain."""
    rule_match = re.search(
        r"^verify-mojo-format-toolchain:[^\n]*\n((?:\t[^\n]*\n?)+)",
        mojo_gates_text,
        re.MULTILINE,
    )
    if rule_match is None:
        raise ValueError("missing verify-mojo-format-toolchain target in src/mojo/quality-gates.mk")
    return _require_match(
        r'test\s+"\$\$actual"\s*=\s*"([^"]+)"',
        rule_match.group(1),
        "mblack package version in verify-mojo-format-toolchain",
    )


def _extract_builder_python_version(root: Path, python_minor: str) -> str:
    wheel_path = root / "tools/quality/src/kamerton_build/triton_wheel/rocm_wheel.py"
    pattern = r"^_BUILDER_PYTHON\s*=\s*\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)"
    match = re.search(pattern, wheel_path.read_text(encoding="utf-8"), re.MULTILINE)
    if match is None:
        raise ValueError("missing pinned _BUILDER_PYTHON in rocm_wheel.py")
    major, minor, patch = match.groups()
    version = f"{major}.{minor}.{patch}"
    if f"{major}.{minor}" != python_minor:
        raise ValueError(
            f"rocm_wheel._BUILDER_PYTHON={version} disagrees with .python-version={python_minor!r}"
        )
    return version


def read_repository_pins(root: Path) -> RepositoryToolPins:
    """Read every CPU Containerfile tool pin directly from its owning repository pin file."""
    python_minor = (root / ".python-version").read_text(encoding="utf-8").strip()
    python_version = _extract_builder_python_version(root, python_minor)
    quality_gates = json.loads((root / "spec/quality-gates.json").read_bytes())
    node_version, chromium_min_major, mblack_cli_version = _extract_frontdoor_pins(quality_gates)
    dotnet_sdk = str(json.loads((root / "global.json").read_bytes())["sdk"]["version"]).strip()
    rust_doc = tomllib.loads((root / "src/rust/rust-toolchain.toml").read_text(encoding="utf-8"))
    rust_toolchain = rust_doc["toolchain"]
    rust_version = str(rust_toolchain["channel"]).strip()
    rust_components = tuple(sorted(str(item) for item in rust_toolchain.get("components", ())))
    rust_targets = tuple(sorted(str(item) for item in rust_toolchain.get("targets", ())))
    julia_doc = tomllib.loads(
        (root / "src/julia/Kamerton/Project.toml").read_text(encoding="utf-8")
    )
    julia_version = str(julia_doc["compat"]["julia"]).lstrip("=").strip()
    mojo_makefile = (root / "src/mojo/Makefile").read_text(encoding="utf-8")
    max_version = _require_match(r"^EXPECTED_MAX_VERSION\s*:=\s*(\S+)", mojo_makefile, "max")
    mojo_build_version = _require_match(
        r"^EXPECTED_MOJO_VERSION\s*:=\s*(.+)$", mojo_makefile, "mojo full version"
    )
    mojo_version = _require_match(
        r"^EXPECTED_MOJO_VERSION\s*:=\s*Mojo\s+(\S+)", mojo_makefile, "mojo"
    )
    mojo_gates = (root / "src/mojo/quality-gates.mk").read_text(encoding="utf-8")
    mblack_version = _extract_mblack_package_version(mojo_gates)
    return RepositoryToolPins(
        args={
            "PYTHON_MINOR": python_minor,
            "PYTHON_VERSION": python_version,
            "NODE_VERSION": node_version,
            "DOTNET_SDK_VERSION": dotnet_sdk,
            "RUST_VERSION": rust_version,
            "JULIA_VERSION": julia_version,
            "MAX_VERSION": max_version,
            "MOJO_VERSION": mojo_version,
            "MOJO_BUILD_VERSION": mojo_build_version,
            "MBLACK_VERSION": mblack_version,
            "MBLACK_CLI_VERSION": mblack_cli_version,
        },
        browser_min_major=chromium_min_major,
        rust_components=rust_components,
        rust_targets=rust_targets,
    )


def _logical_instructions(text: str) -> list[tuple[str, str]]:
    """Collapse backslash-continued non-comment Containerfile lines into (VERB, body) pairs."""
    instructions: list[tuple[str, str]] = []
    buffer = ""
    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.endswith("\\"):
            buffer += stripped[:-1] + " "
            continue
        statement = (buffer + stripped).strip()
        buffer = ""
        if statement and not statement.startswith("#"):
            parts = statement.split(None, 1)
            instructions.append((parts[0].upper(), parts[1] if len(parts) > 1 else ""))
    if buffer.strip():
        parts = buffer.strip().split(None, 1)
        instructions.append((parts[0].upper(), parts[1] if len(parts) > 1 else ""))
    return instructions


def _parse_key_values(body: str) -> dict[str, str]:
    pairs: dict[str, str] = {}
    for match in re.finditer(r'([A-Za-z_][A-Za-z0-9_]*)=(?:"([^"]*)"|\'([^\']*)\'|(\S+))', body):
        value = next(group for group in match.groups()[1:] if group is not None)
        pairs[match.group(1)] = value
    return pairs


def _check_telemetry_env(name: str, observed_env: dict[str, str]) -> list[str]:
    errors: list[str] = []
    for key, expected in REQUIRED_TELEMETRY_ENV.items():
        if key not in observed_env:
            errors.append(f"{name}: missing required telemetry ENV {key}={expected!r}")
        elif observed_env[key] != expected:
            errors.append(f"{name}: ENV {key}={observed_env[key]!r} differs from {expected!r}")
    errors.extend(
        f"{name}: ENV must not preset {forbidden}"
        for forbidden in sorted(FORBIDDEN_ENV_KEYS)
        if forbidden in observed_env
    )
    return errors


def _check_run_expressions(name: str, combined: str, pins: RepositoryToolPins) -> list[str]:
    errors = [
        f"{name}: RUN references project build/cache path {marker!r}"
        for marker in _FORBIDDEN_CACHE_MARKERS
        if marker in combined
    ]
    errors.extend(
        f"{name}: RUN contains forbidden repo/unpinned-installer/shell marker {marker!r}"
        for marker in _FORBIDDEN_RUN_MARKERS
        if marker in combined
    )
    errors.extend(
        f"{name}: RUN violates container rule ({reason})"
        for pattern, reason in _FORBIDDEN_RUN_PATTERNS
        if re.search(pattern, combined)
    )
    floor_pattern = rf"-ge\s+['\"]?{re.escape(pins.browser_min_major)}\b"
    if re.search(floor_pattern, combined):
        errors.append(
            f"{name}: RUN violates container rule "
            "(browser major floor must come solely from spec/quality-gates.json)"
        )
    errors.extend(
        f"{name}: RUN lacks required download integrity/host check token {token!r}"
        for token in _REQUIRED_INTEGRITY_TOKENS
        if token not in combined
    )
    errors.extend(
        f"{name}: RUN lacks pinned install/verification expression {expr!r} for {pin_name}"
        for pin_name, expressions in _REQUIRED_RUN_EXPRESSIONS.items()
        for expr in expressions
        if expr not in combined
    )
    ordered_steps = (
        (
            'sha256sum --check "${tmpdir}/uv.sha256"',
            'tar -xzf "${tmpdir}/${tarball}" -C "${tmpdir}"',
            "uv archive checksum verification must precede extraction",
        ),
        (
            'ln -sf "$py_bin" "/usr/local/bin/python${PYTHON_MINOR}"',
            '"python${PYTHON_MINOR}" -m venv /opt/venvs/mojo',
            "pinned uv Python symlink must precede Mojo venv creation",
        ),
    )
    errors.extend(
        f"{name}: {reason}"
        for first, second, reason in ordered_steps
        if first in combined
        and second in combined
        and combined.index(first) > combined.index(second)
    )
    if _REQUIRED_DOTNET_INSTALL_LOCATION_WRITE.search(combined) is None:
        errors.append(
            f"{name}: RUN lacks exact /etc/dotnet/install_location write for DOTNET_SDK_VERSION"
        )
    errors.extend(
        f"{name}: RUN hard-codes {pin_name}={found!r} instead of pinned {pins.args[pin_name]!r}"
        for pin_name, pattern in _LITERAL_SUBSTITUTION_PATTERNS
        for found in re.findall(pattern, combined)
        if found != pins.args[pin_name]
    )
    return errors


def _check_run_inventory(name: str, combined: str, pins: RepositoryToolPins) -> list[str]:
    errors = [
        f"{name}: RUN does not install pinned Rust component {component!r}"
        for component in pins.rust_components
        if not re.search(rf"rustup\s+component\s+add\b.*\b{re.escape(component)}\b", combined)
    ]
    errors.extend(
        f"{name}: RUN does not install pinned Rust target {target!r}"
        for target in pins.rust_targets
        if not re.search(rf"rustup\s+target\s+add\b.*\b{re.escape(target)}\b", combined)
    )
    if "fedora" in name:
        if not re.search(r"dnf\s+install\b.*\bchromium\b", combined):
            errors.append(f"{name}: RUN does not install native Fedora chromium")
        if not re.search(r"dnf\s+install\b.*\bpython3\b", combined):
            errors.append(f"{name}: RUN does not install explicit python3 package")
        if re.search(r"dnf\s+install\b[^&]*\bpython(?:\$\{?PYTHON_MINOR\}?|\d+\.\d+)", combined):
            errors.append(
                f"{name}: Fedora RUN must install pinned CPython via uv, "
                "not distro python${PYTHON_MINOR}"
            )
        errors.extend(
            f"{name}: Fedora RUN lacks required browser verification token {token!r}"
            for token in _FEDORA_REQUIRED_RUN_TOKENS
            if token not in combined
        )
    if "ubuntu" in name:
        if not re.search(r"apt-get\s+install\b.*\bpython3\b", combined):
            errors.append(f"{name}: RUN does not install explicit python3 package")
        errors.extend(
            f"{name}: Ubuntu RUN lacks required Google Chrome condition token {token!r}"
            for token in _UBUNTU_REQUIRED_RUN_TOKENS
            if token not in combined
        )
        if _REQUIRED_UBUNTU_CHROME_CLEANUP.search(combined) is None:
            errors.append(
                f"{name}: Ubuntu RUN lacks post-install removal of all Google apt sources "
                "and build-time keyring"
            )
        if '"MetricsReportingEnabled": true' in combined:
            errors.append(f"{name}: Ubuntu RUN enables Chrome MetricsReportingEnabled")
    return errors


def verify_containerfile(path: Path, pins: RepositoryToolPins) -> list[str]:
    """Validate one Containerfile's ARG pins, telemetry ENV, and non-comment RUN steps."""
    text = path.read_text(encoding="utf-8")
    observed_args: dict[str, str] = {}
    observed_env: dict[str, str] = {}
    run_bodies: list[str] = []
    errors: list[str] = []
    for verb, body in _logical_instructions(text):
        if verb in _FORBIDDEN_INSTRUCTIONS:
            errors.append(f"{path.name}: forbidden {verb} instruction bakes files into image")
        elif verb == "ARG":
            observed_args.update(_parse_key_values(body))
        elif verb == "ENV":
            observed_env.update(_parse_key_values(body))
        elif verb == "RUN":
            run_bodies.append(body)
    errors.extend(
        f"{path.name}: ARG {key}={observed_args.get(key)!r} differs from repo pin {expected!r}"
        for key, expected in pins.args.items()
        if observed_args.get(key) != expected
    )
    errors.extend(
        f"{path.name}: missing pinned ARG {required_uv_arg}"
        for required_uv_arg in ("UV_VERSION", "UV_SHA256")
        if not observed_args.get(required_uv_arg)
    )
    if (
        "ubuntu" in path.name
        and observed_args.get("GOOGLE_CHROME_KEY_FPR") != GOOGLE_CHROME_KEY_FPR
    ):
        errors.append(
            f"{path.name}: ARG GOOGLE_CHROME_KEY_FPR="
            f"{observed_args.get('GOOGLE_CHROME_KEY_FPR')!r} differs from pinned "
            f"{GOOGLE_CHROME_KEY_FPR!r}"
        )
    errors.extend(
        f"{path.name}: forbidden ARG {forbidden} duplicates spec/quality-gates.json floor"
        for forbidden in sorted(_FORBIDDEN_ARGS)
        if forbidden in observed_args
    )
    errors.extend(_check_telemetry_env(path.name, observed_env))
    combined = "\n".join(run_bodies)
    errors.extend(_check_run_expressions(path.name, combined, pins))
    errors.extend(_check_run_inventory(path.name, combined, pins))
    return errors


def check_container_files(root: Path) -> list[str]:
    """Verify every required CPU Containerfile under ``containers/`` against repository pins."""
    containers_root = root / _CONTAINERS_DIR
    files = sorted(containers_root.glob("*.Containerfile")) if containers_root.is_dir() else []
    if not files:
        return ["containers/ contains no *.Containerfile definitions"]
    pins = read_repository_pins(root)
    errors = [
        f"containers/ missing required Containerfile {expected}"
        for expected in EXPECTED_CONTAINERFILES
        if not (containers_root / expected).is_file()
    ]
    for path in files:
        errors.extend(verify_containerfile(path, pins))
    return errors
