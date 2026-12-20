"""Verify installed container tool outputs against live repository pins without overrides."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from .container_pins import RepositoryToolPins, read_repository_pins
from .host_prerequisites import probe_browser_launch
from .ubuntu_chrome_audit import (
    _REQUIRED_CHROME_POLICY,
    CHROME_CRON_PATH,
    CHROME_KEYRING_PATH,
    CHROME_POLICY_PATH,
    audit_ubuntu_chrome_policy,
)

_CHROME_BROWSER_NAMES = frozenset({"google-chrome", "google-chrome-stable"})
_ALLOWED_BROWSER_NAMES = frozenset({"chromium-browser", *_CHROME_BROWSER_NAMES})
_MAX_PACKAGE_NAMES = ("max", "max-mojo-libs", "max-core", "mblack")


def _extract_major(output: str) -> int | None:
    match = re.search(r"(\d+)\.\d+", output)
    return int(match.group(1)) if match else None


def _run_subprocess_probe(command: tuple[str, ...]) -> tuple[bool, str]:
    try:
        completed = subprocess.run(
            list(command), capture_output=True, text=True, timeout=30, check=False
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, str(exc)
    output = (completed.stdout or "").strip() or (completed.stderr or "").strip()
    return completed.returncode == 0, output


def _check_exact_installed_tools(
    args: Mapping[str, str], probe: Callable[[tuple[str, ...]], tuple[bool, str]]
) -> list[str]:
    checks: tuple[tuple[str, tuple[str, ...], Callable[[str], bool], str], ...] = (
        (
            "python",
            (f"python{args['PYTHON_MINOR']}", "--version"),
            lambda out: out == f"Python {args['PYTHON_VERSION']}",
            f"Python {args['PYTHON_VERSION']}",
        ),
        (
            "node",
            ("node", "--version"),
            lambda out: out == f"v{args['NODE_VERSION']}",
            f"v{args['NODE_VERSION']}",
        ),
        (
            "dotnet",
            ("dotnet", "--version"),
            lambda out: out == args["DOTNET_SDK_VERSION"],
            args["DOTNET_SDK_VERSION"],
        ),
        (
            "rustc",
            ("rustc", f"+{args['RUST_VERSION']}", "--version"),
            lambda out: out.startswith(f"rustc {args['RUST_VERSION']} "),
            f"rustc {args['RUST_VERSION']} ...",
        ),
        (
            "julia",
            ("julia", "--version"),
            lambda out: out == f"julia version {args['JULIA_VERSION']}",
            f"julia version {args['JULIA_VERSION']}",
        ),
        (
            "mojo",
            ("mojo", "--version"),
            lambda out: out == args["MOJO_BUILD_VERSION"],
            args["MOJO_BUILD_VERSION"],
        ),
        (
            "mblack_cli",
            ("mblack", "--version"),
            lambda out: bool(
                re.search(
                    rf"(?<![0-9A-Za-z._-]){re.escape(args['MBLACK_CLI_VERSION'])}(?![0-9A-Za-z._-])",
                    out,
                )
            ),
            args["MBLACK_CLI_VERSION"],
        ),
    )
    errors: list[str] = []
    for label, command, predicate, expected in checks:
        ok, output = probe(command)
        if not ok or not predicate(output.strip()):
            errors.append(
                f"installed {label} {output.strip()!r} differs from repo pin {expected!r}"
            )
    return errors


def _check_rust_and_browser_installed(
    pins: RepositoryToolPins,
    probe: Callable[[tuple[str, ...]], tuple[bool, str]],
    browser_executable: str,
    *,
    check_headless_browser: bool = False,
) -> list[str]:
    errors: list[str] = []
    rust_version = pins.args["RUST_VERSION"]
    components_ok, components_output = probe(
        ("rustup", "component", "list", "--installed", "--toolchain", rust_version)
    )
    component_lines = components_output.splitlines() if components_ok else []
    errors.extend(
        f"installed Rust toolchain lacks pinned component {component!r}"
        for component in pins.rust_components
        if not any(line.startswith(component) for line in component_lines)
    )
    targets_ok, targets_output = probe(
        ("rustup", "target", "list", "--installed", "--toolchain", rust_version)
    )
    target_lines = {line.strip() for line in targets_output.splitlines()} if targets_ok else set()
    errors.extend(
        f"installed Rust toolchain lacks pinned target {target!r}"
        for target in pins.rust_targets
        if target not in target_lines
    )
    browser_ok, browser_out = probe((browser_executable, "--version"))
    if not browser_ok or not browser_out.strip():
        errors.append(
            f"installed browser {browser_executable} failed --version: {browser_out.strip()!r}"
        )
        return errors
    browser_major = _extract_major(browser_out)
    min_major = int(pins.browser_min_major)
    if browser_major is None:
        errors.append(
            f"installed browser {browser_executable} version could not be parsed: "
            f"{browser_out.strip()!r}"
        )
        return errors
    if browser_major < min_major:
        errors.append(
            f"installed browser {browser_executable} {browser_out.strip()!r} is below "
            "the floor in spec/quality-gates.json"
        )
        return errors
    if check_headless_browser:
        launched, detail = probe_browser_launch(browser_executable, lambda argv: probe(tuple(argv)))
        if not launched:
            errors.append(
                f"installed browser {browser_executable} failed headless DOM check: {detail!r}"
            )
    return errors


def _check_max_packages(args: Mapping[str, str], max_packages: Mapping[str, str]) -> list[str]:
    expected_pairs = (
        ("max", args["MAX_VERSION"]),
        ("max-mojo-libs", args["MAX_VERSION"]),
        ("max-core", args["MAX_VERSION"]),
        ("mblack", args["MBLACK_VERSION"]),
    )
    return [
        f"installed package {package_name}={max_packages.get(package_name)!r} "
        f"differs from {expected!r}"
        for package_name, expected in expected_pairs
        if max_packages.get(package_name) != expected
    ]


def probe_max_packages(
    max_python: str, probe: Callable[[tuple[str, ...]], tuple[bool, str]]
) -> dict[str, str]:
    """Query importlib.metadata package versions from the container's MAX/Mojo Python venv."""
    script = (
        "import importlib.metadata as metadata, json, sys; "
        "versions = {};\n"
        "for package_name in sys.argv[1:]:\n"
        "    try:\n"
        "        versions[package_name] = metadata.version(package_name)\n"
        "    except metadata.PackageNotFoundError:\n"
        "        versions[package_name] = ''\n"
        "print(json.dumps(versions))"
    )
    ok, raw = probe((max_python, "-c", script, *_MAX_PACKAGE_NAMES))
    if not ok:
        return {}
    try:
        parsed = json.loads(raw)
    except ValueError:
        return {}
    return (
        {str(key): str(value) for key, value in parsed.items()} if isinstance(parsed, dict) else {}
    )


def verify_installed_tools(
    root: Path,
    probe: Callable[[tuple[str, ...]], tuple[bool, str]],
    *,
    browser_executable: str = "chromium-browser",
    max_packages: Mapping[str, str] | None = None,
    check_headless_browser: bool = False,
) -> list[str]:
    """Verify actual installed container tool outputs against live repo pins (no overrides)."""
    pins = read_repository_pins(root)
    errors = [
        *_check_exact_installed_tools(pins.args, probe),
        *_check_rust_and_browser_installed(
            pins,
            probe,
            browser_executable,
            check_headless_browser=check_headless_browser,
        ),
    ]
    if max_packages is not None:
        errors.extend(_check_max_packages(pins.args, max_packages))
    return errors


def _network_interfaces() -> list[str]:
    net_dir = Path("/sys/class/net")
    return sorted(entry.name for entry in net_dir.iterdir()) if net_dir.is_dir() else []


def _is_ubuntu_os(os_release_path: Path = Path("/etc/os-release")) -> bool:
    if not os_release_path.is_file():
        return False
    for line in os_release_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("ID="):
            return line.split("=", 1)[1].strip().strip('"').lower() == "ubuntu"
    return False


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Verify installed container tools against mounted repository pins."
    )
    parser.add_argument("--repository-root", type=Path, default=Path())
    parser.add_argument(
        "--browser",
        default="chromium-browser",
        help="Browser selector or path (basename must be chromium-browser, google-chrome, "
        "or google-chrome-stable).",
    )
    parser.add_argument("--max-python", default="/opt/venvs/mojo/bin/python")
    parser.add_argument(
        "--check-headless-browser",
        action="store_true",
        default=True,
        help="Run headless browser DOM launch check (default: enabled).",
    )
    parser.add_argument(
        "--check-ubuntu-chrome-policy",
        action="store_true",
        default=None,
        help=(
            "Audit Ubuntu Chrome policy/apt scope (default: on for Ubuntu OS or Chrome selectors)."
        ),
    )
    parser.add_argument("--json", action="store_true")
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    probe: Callable[[tuple[str, ...]], tuple[bool, str]] = _run_subprocess_probe,
    os_release_path: Path = Path("/etc/os-release"),
) -> int:
    """Run live container tool, MAX package, browser floor/DOM, and Ubuntu Chrome audits.

    ``status`` reports installed-tool and Chrome-policy verification only; ``network_interfaces``
    and ``loopback_only`` are recorded as a separate observation, not asserted by ``status``.
    """
    args = _build_parser().parse_args(list(argv) if argv is not None else None)
    root = args.repository_root.resolve()
    browser_name = Path(args.browser).name
    errors: list[str] = []
    if browser_name not in _ALLOWED_BROWSER_NAMES:
        errors.append(
            f"unsupported browser selector {args.browser!r}; expected one of "
            f"{sorted(_ALLOWED_BROWSER_NAMES)}"
        )
    check_ubuntu_policy = (
        (browser_name in _CHROME_BROWSER_NAMES or _is_ubuntu_os(os_release_path))
        if args.check_ubuntu_chrome_policy is None
        else bool(args.check_ubuntu_chrome_policy)
    )
    if check_ubuntu_policy and not errors:
        errors.extend(audit_ubuntu_chrome_policy(probe=probe))
    max_packages = probe_max_packages(args.max_python, probe) if not errors else {}
    headless_checked = False
    headless_passed: bool | None = None
    if not errors:
        errors.extend(
            verify_installed_tools(
                root,
                probe,
                browser_executable=args.browser,
                max_packages=max_packages,
                check_headless_browser=False,
            )
        )
        if args.check_headless_browser and not errors:
            headless_checked = True
            launched, detail = probe_browser_launch(args.browser, lambda argv: probe(tuple(argv)))
            headless_passed = launched
            if not launched:
                errors.append(
                    f"installed browser {args.browser} failed headless DOM check: {detail!r}"
                )
    interfaces = _network_interfaces()
    payload: dict[str, Any] = {
        "status": "passed" if not errors else "failed",
        "browser": args.browser,
        "max_packages": max_packages,
        "headless_checked": headless_checked,
        "headless_passed": headless_passed,
        "ubuntu_chrome_policy_checked": check_ubuntu_policy,
        "network_interfaces": interfaces,
        "loopback_only": interfaces == ["lo"],
        "errors": errors,
    }
    if args.json:
        sys.stdout.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    elif errors:
        for item in errors:
            sys.stderr.write(f"ERROR: {item}\n")
    else:
        sys.stdout.write(
            f"OK: container tools verified ({args.browser}); "
            f"network_observation loopback_only={payload['loopback_only']} "
            "(separate observation, not gated by status)\n"
        )
    return 0 if not errors else 1


__all__ = [
    "CHROME_CRON_PATH",
    "CHROME_KEYRING_PATH",
    "CHROME_POLICY_PATH",
    "_REQUIRED_CHROME_POLICY",
    "audit_ubuntu_chrome_policy",
    "main",
    "probe_max_packages",
    "verify_installed_tools",
]

if __name__ == "__main__":
    raise SystemExit(main())
