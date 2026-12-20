"""Negative and fallback controls for real SDK, .NET manifest, and browser prerequisites."""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from kamerton_build import doctor, execution, native_rows
from kamerton_build.adapters import rust_native_inputs
from kamerton_build.prerequisites import host_prerequisites
from kamerton_quality.coverage_execution.coverage_environment_hosts import selected_test_executable

from tools.quality.tests.build_frontdoor.build_frontdoor_support import ROOT, repository
from tools.quality.tests.native_toolchains.test_doctor_environment import _matching_probes


def _make_executable(path: Path, body: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    path.chmod(0o755)
    return path


def _populate_mojo_sdk(root: Path) -> Path:
    for relative, executable in (
        ("include/hsa/hsa.h", False),
        ("include/hsa/hsa_ext_amd.h", False),
        ("lib/llvm/bin/llvm-objdump", True),
        ("lib/llvm/lib/libLLVM.so.24.0git", False),
    ):
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        content = "#!/bin/sh\nexit 0\n" if executable else "/* fixture */\n"
        target.write_text(content, encoding="utf-8")
        if executable:
            target.chmod(0o755)
    return root.resolve()


@pytest.mark.parametrize(
    ("engine", "family", "expected_fragment"),
    [
        pytest.param("julia", "julia", "include/hip/hip_runtime_api.h", id="julia-wrong-rocm-dir"),
        pytest.param("mojo", "mojo", "include/hsa/hsa.h", id="mojo-wrong-rocm-dir"),
        pytest.param("cpp_hip", "cpp", "include/hip/hip_runtime_api.h", id="cpp-wrong-rocm-dir"),
        pytest.param("rust_burn", "rust", "hipconfig", id="rust-burn-wrong-rocm-dir"),
    ],
)
def test_should_reject_existing_non_sdk_directory_as_rocm_path_when_doctor_checks_mixed_or_gpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    engine: str,
    family: str,
    expected_fragment: str,
) -> None:
    # Given: matching tool probes, a real existing directory (.config), and no ROCm SDK files.
    registry = repository(tmp_path)
    _matching_probes(registry, monkeypatch)
    monkeypatch.delenv(host_prerequisites.BROWSER_ENV_VAR, raising=False)
    monkeypatch.setattr("kamerton_build.doctor.shutil.which", lambda _name: "/fixture/tool")
    bogus_sdk = (tmp_path / ".config").resolve()
    monkeypatch.setenv("ROCM_PATH", bogus_sdk.as_posix())
    # When: doctor inspects the mixed/GPU route with the bogus existing directory.
    report = doctor.inspect(registry, registry.select(None, engine))
    row = next(item for item in report["toolchains"] if item["family"] == family)
    # Then: doctor fails naming the missing real SDK file/tool, never claiming ready.
    assert row["status"] == "missing_or_mismatched"
    assert any(expected_fragment in item for item in row["missing_prerequisites"])
    if engine in {"julia", "mojo", "rust_burn"}:
        cpu_report = doctor.inspect(registry, registry.select(None, engine), route="cpu")
        cpu_row = next(item for item in cpu_report["toolchains"] if item["family"] == family)
        assert cpu_row["status"] == "ready"


def test_should_discover_mojo_sdk_via_hipconfig_when_rocm_path_is_unset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: ROCM_PATH unset and hipconfig --rocmpath returning a valid synthetic Mojo SDK root.
    registry = repository(tmp_path)
    _matching_probes(registry, monkeypatch)
    monkeypatch.delenv("ROCM_PATH", raising=False)
    sdk_root = _populate_mojo_sdk(tmp_path / "custom-rocm")
    base_probe = doctor._probe

    def probe(argv: list[str], root: str) -> tuple[bool, str]:
        if argv == ["hipconfig", "--rocmpath"]:
            return True, sdk_root.as_posix()
        return base_probe(argv, root)

    monkeypatch.setattr(doctor, "_probe", probe)
    monkeypatch.setattr("kamerton_build.doctor.shutil.which", lambda _name: "/fixture/tool")
    # When: doctor inspects Mojo with a valid hipconfig-discovered SDK, then without hsa.h.
    ready = doctor.inspect(registry, registry.select(None, "mojo"))
    ready_mojo = next(row for row in ready["toolchains"] if row["family"] == "mojo")
    (sdk_root / "include/hsa/hsa.h").unlink()
    broken = doctor.inspect(registry, registry.select(None, "mojo"))
    broken_mojo = next(row for row in broken["toolchains"] if row["family"] == "mojo")
    # Then: doctor follows hipconfig --rocmpath, rejects an incomplete SDK, and refuses when
    # hipconfig is absent (matching src/mojo/Makefile, never falling back to /opt/rocm).
    assert ready_mojo["status"] == "ready"
    assert ready_mojo["rocm_root"] == sdk_root.as_posix()
    assert broken_mojo["status"] == "missing_or_mismatched"
    assert any("include/hsa/hsa.h" in item for item in broken_mojo["missing_prerequisites"])
    monkeypatch.setattr(
        "kamerton_build.doctor.shutil.which",
        lambda name: None if name == "hipconfig" else "/fixture/tool",
    )
    no_hipconfig = doctor.inspect(registry, registry.select(None, "mojo"))
    no_hipconfig_mojo = next(row for row in no_hipconfig["toolchains"] if row["family"] == "mojo")
    assert no_hipconfig_mojo["status"] == "missing_or_mismatched"
    assert any("hipconfig" in item for item in no_hipconfig_mojo["missing_prerequisites"])


def test_should_fail_dotnet_doctor_when_tool_manifest_is_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a checkout missing .config/dotnet-tools.json.
    registry = repository(tmp_path)
    (tmp_path / ".config/dotnet-tools.json").unlink()
    monkeypatch.setattr(doctor, "_probe", lambda *_args: (True, registry.version("dotnet")))
    monkeypatch.setattr("kamerton_build.doctor.shutil.which", lambda _name: "/fixture/tool")
    # When: doctor inspects dotnet_educational.
    report = doctor.inspect(registry, registry.select(None, "dotnet_educational"))
    dotnet_row = next(row for row in report["toolchains"] if row["family"] == "dotnet")
    # Then: doctor fails naming the missing manifest rather than skipping the check.
    assert dotnet_row["status"] == "missing_or_mismatched"
    assert any("dotnet-tools.json" in item for item in dotnet_row["missing_prerequisites"])


def test_should_select_working_browser_when_earlier_candidates_are_old_or_shims(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: chromium-browser is old (120), chromium is a version-only shim (157, launch fails),
    # and google-chrome is 157 and launches headlessly.
    registry = repository(tmp_path)
    _matching_probes(registry, monkeypatch)
    monkeypatch.delenv(host_prerequisites.BROWSER_ENV_VAR, raising=False)
    base_probe = doctor._probe

    def probe(argv: list[str], root: str) -> tuple[bool, str]:
        executable = argv[0]
        dom_probe = "--dump-dom" in argv
        responses: dict[str, tuple[bool, str]] = {
            "chromium-browser": (
                True,
                "<html><head></head><body></body></html>"
                if dom_probe
                else "Chromium 120.0.6099.109",
            ),
            "chromium": (
                (True, "Chromium 157.0.7000.1")
                if "--version" in argv
                else (False, "cannot launch snap shim inside container")
            ),
            # Echoes version with exit 0 for every invocation, including --dump-dom (no HTML).
            "chrome-headless-shell": (True, "Chromium 158.0.7000.5"),
            "google-chrome": (
                True,
                "<html><head></head><body></body></html>"
                if dom_probe
                else "Google Chrome 157.0.7000.9",
            ),
        }
        return responses[executable] if executable in responses else base_probe(argv, root)

    monkeypatch.setattr(doctor, "_probe", probe)
    monkeypatch.setattr(
        "kamerton_build.doctor.shutil.which",
        lambda name: f"/fixture/{name}",
    )
    # When: doctor inspects rust_educational.
    report = doctor.inspect(registry, registry.select(None, "rust_educational"))
    rust = next(row for row in report["toolchains"] if row["family"] == "rust")
    # Then: doctor skips the old browser, snap shim, AND exit-0 version-echoing stub.
    assert rust["status"] == "ready"
    assert rust["tool_versions"]["chromium-browser"]["executable"] == "google-chrome"


def test_should_fail_explicit_chromium_bin_when_version_succeeds_but_launch_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: explicit KAMERTON_CHROMIUM_BIN points at a version-only shim, while chromium works.
    shim = _make_executable(
        tmp_path / "version-only-shim",
        '#!/bin/sh\nif [ "$1" = "--version" ]; then echo \'Chromium 158.0.0.1\'; exit 0; fi\n'
        "echo 'snap launch denied' >&2\nexit 1\n",
    )
    registry = repository(tmp_path)
    _matching_probes(registry, monkeypatch)
    monkeypatch.setenv(host_prerequisites.BROWSER_ENV_VAR, shim.as_posix())
    base_probe = doctor._probe

    def probe(argv: list[str], root: str) -> tuple[bool, str]:
        if argv[0] == shim.as_posix():
            completed = subprocess.run(argv, capture_output=True, text=True, check=False)
            return completed.returncode == 0, completed.stdout.strip() or completed.stderr.strip()
        return base_probe(argv, root)

    monkeypatch.setattr(doctor, "_probe", probe)
    monkeypatch.setattr("kamerton_build.doctor.shutil.which", lambda _name: "/fixture/tool")
    # When: doctor inspects rust_educational.
    report = doctor.inspect(registry, registry.select(None, "rust_educational"))
    rust = next(row for row in report["toolchains"] if row["family"] == "rust")
    # Then: the explicit broken setting is fatal and never falls back to another browser.
    assert rust["status"] == "missing_or_mismatched"
    assert "chromium-browser" in rust["missing_tools"]


def test_should_never_launch_below_floor_browser_when_resolving_auto_or_explicit_paths(
    tmp_path: Path,
) -> None:
    # Given: a recording probe where chromium-browser is old (120) and google-chrome is 159,
    # plus an explicit KAMERTON_CHROMIUM_BIN pointing at a real executable old (120) browser.
    old_chrome = _make_executable(tmp_path / "old-chrome", "#!/bin/sh\necho Chromium 120.0.0.1\n")
    auto_calls: list[list[str]] = []

    def auto_probe(argv: list[str]) -> tuple[bool, str]:
        auto_calls.append(list(argv))
        if argv[0] == "chromium-browser":
            return True, "Chromium 120.0.6099.109"
        if argv[0] == "google-chrome":
            return (
                (True, "<html><head></head><body></body></html>")
                if "--dump-dom" in argv
                else (True, "Google Chrome 159.0.7000.1")
            )
        return False, "absent"

    explicit_calls: list[list[str]] = []

    def explicit_probe(argv: list[str]) -> tuple[bool, str]:
        explicit_calls.append(list(argv))
        return True, "Chromium 120.0.6099.109"

    # When: resolve_browser_executable runs with required=">=157" on both auto and explicit paths.
    auto_resolved, auto_observed = host_prerequisites.resolve_browser_executable(
        {},
        which=lambda name: (
            f"/usr/bin/{name}" if name in {"chromium-browser", "google-chrome"} else None
        ),
        probe=auto_probe,
        required=">=157",
    )
    explicit_resolved, explicit_observed = host_prerequisites.resolve_browser_executable(
        {host_prerequisites.BROWSER_ENV_VAR: old_chrome.as_posix()},
        which=lambda name: name,
        probe=explicit_probe,
        required=">=157",
    )
    # Then: neither auto-discovery nor explicit KAMERTON_CHROMIUM_BIN ever launches --headless
    # on a browser below >=157, and explicit below-floor returns None (no override path).
    assert auto_resolved == "google-chrome"
    assert "159.0.7000.1" in auto_observed
    assert ["chromium-browser", "--version"] in auto_calls
    assert not any(call[0] == "chromium-browser" and "--headless" in call for call in auto_calls)
    assert any(call[0] == "google-chrome" and "--headless" in call for call in auto_calls)
    assert explicit_resolved is None
    assert "below >=157" in explicit_observed
    assert explicit_calls == [[old_chrome.as_posix(), "--version"]]


def test_should_skip_shim_and_refuse_old_browser_when_node_driver_runs(
    tmp_path: Path,
) -> None:
    # Given: isolated browser PATH (no host Chromium visible) with a broken 157 shim, an old 120
    # browser, and a working-version 157 candidate that reports its launch.
    node_executable = selected_test_executable(ROOT, "node")
    assert node_executable is not None
    bin_dir = tmp_path / "bin"
    _make_executable(
        bin_dir / "chromium-browser",
        '#!/bin/sh\nif [ "$1" = "--version" ]; then echo \'Chromium 157.0.0.1\'; exit 0; fi\n'
        "echo 'SHIM_LAUNCH_REFUSED' >&2\nexit 1\n",
    )
    _make_executable(
        bin_dir / "chromium",
        '#!/bin/sh\nif [ "$1" = "--version" ]; then echo \'Chromium 120.0.0.1\'; exit 0; fi\n'
        "echo 'OLD_BROWSER_LAUNCHED' >&2\nexit 41\n",
    )
    dummy_wasm = tmp_path / "dummy.wasm"
    dummy_wasm.write_bytes(b"\x00asm\x01\x00\x00\x00")
    ignored_vars = {host_prerequisites.BROWSER_ENV_VAR}
    base_env = {key: value for key, value in os.environ.items() if key not in ignored_vars}
    base_env["PATH"] = str(bin_dir)
    command = [
        node_executable,
        str(ROOT / "src/rust/wasm/driver/check-browser.mjs"),
        "--engine",
        "educational",
        str(dummy_wasm),
    ]
    # When: check-browser.mjs runs with only a broken shim and an old 120 browser,
    # then with a matching 157 google-chrome candidate added.
    without_matching = subprocess.run(
        command, env=base_env, capture_output=True, text=True, timeout=20, check=False
    )
    _make_executable(
        bin_dir / "google-chrome",
        '#!/bin/sh\nif [ "$1" = "--version" ]; then echo \'Google Chrome 157.0.0.9\'; exit 0; fi\n'
        "echo 'MATCHING_CANDIDATE_LAUNCHED' >&2\nexit 42\n",
    )
    with_matching = subprocess.run(
        command, env=base_env, capture_output=True, text=True, timeout=20, check=False
    )
    # Then: Node refuses the 120 browser against spec/quality-gates.json floor (no override bypass),
    # and when a matching 157 candidate exists, Node skips both shim and 120 to launch 157.
    assert without_matching.returncode != 0
    assert "SHIM_LAUNCH_REFUSED" in without_matching.stderr
    assert "OLD_BROWSER_LAUNCHED" not in without_matching.stderr
    assert "below >=157" in without_matching.stderr
    assert with_matching.returncode != 0
    assert "MATCHING_CANDIDATE_LAUNCHED" in with_matching.stderr
    assert "OLD_BROWSER_LAUNCHED" not in with_matching.stderr


def test_should_scope_chromium_bin_env_when_only_browser_rows_need_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: KAMERTON_CHROMIUM_BIN is set in the caller shell.
    monkeypatch.setenv(host_prerequisites.BROWSER_ENV_VAR, "/opt/custom/chromium")
    # When: the closed command environment and per-row inputs are constructed.
    ordinary_env = execution.environment(root=tmp_path)
    non_browser_inputs = native_rows._row_inputs(tmp_path, ("cargo", "test"), {})
    browser_inputs = native_rows._row_inputs(
        tmp_path, ("node", "src/rust/wasm/driver/check-browser.mjs", "a.wasm"), {}
    )
    # Then: ordinary/benchmark environments omit it; only check-browser.mjs receives it.
    assert host_prerequisites.BROWSER_ENV_VAR not in ordinary_env
    assert host_prerequisites.BROWSER_ENV_VAR not in non_browser_inputs
    assert browser_inputs[host_prerequisites.BROWSER_ENV_VAR] == "/opt/custom/chromium"


@pytest.mark.parametrize(
    "engine_id",
    [
        pytest.param("python_jax", id="python-jax"),
        pytest.param("python_iree", id="python-iree"),
    ],
)
def test_should_require_rocm_for_mixed_python_engines_when_cpu_route_is_not_selected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    engine_id: str,
) -> None:
    # Given: a checkout with matching Python tools but no ROCm SDK.
    registry = repository(tmp_path)
    _matching_probes(registry, monkeypatch)
    monkeypatch.setenv("ROCM_PATH", str(tmp_path / "absent-rocm"))
    monkeypatch.setattr("kamerton_build.doctor.shutil.which", lambda _name: "/fixture/tool")
    # When: doctor inspects python_jax/python_iree without --route vs with --route cpu.
    mixed_report = doctor.inspect(registry, registry.select(None, engine_id))
    cpu_report = doctor.inspect(registry, registry.select(None, engine_id), route="cpu")
    mixed_python = next(row for row in mixed_report["toolchains"] if row["family"] == "python")
    cpu_python = next(row for row in cpu_report["toolchains"] if row["family"] == "python")
    # Then: default mixed inspection fails with --route cpu hint; --route cpu is ready.
    assert mixed_python["status"] == "missing_or_mismatched"
    assert any("--route cpu" in item for item in mixed_python["missing_prerequisites"])
    assert cpu_python["status"] == "ready"


def test_should_print_unavailable_tool_details_when_doctor_reports_failure() -> None:
    # Given: a doctor row whose browser shim failed headless launch and a tool whose probe failed.
    row = {
        "family": "rust",
        "status": "missing_or_mismatched",
        "fix": "Install tools.",
        "observed": "rustc 1.100.1",
        "missing_tools": ["chromium-browser"],
        "tool_versions": {
            "chromium-browser": {
                "available": False,
                "observed": (
                    "No working headless Chromium or Chrome found; "
                    "skipped failing candidates: chromium-browser (snap launch denied)"
                ),
            },
            "node": {
                "available": False,
                "observed": "node --version failed: EACCES",
            },
        },
        "missing_environment": [],
        "missing_prerequisites": [],
        "version_mismatches": [],
    }
    # When: doctor formats the plain failure text.
    text = doctor.format_failure_message([row])
    # Then: observed details for both unavailable tools are printed rather than bare "Missing:".
    assert "Missing: chromium-browser" not in text
    assert "Unavailable tools:" in text
    assert "snap launch denied" in text
    assert "node: node --version failed: EACCES" in text


def test_should_reject_empty_or_relative_path_when_searching_rocm_hipconfig(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a valid ROCm hipconfig inside ROCM_PATH and another hipconfig in cwd with PATH=:<rocm>.
    rocm_root = tmp_path / "rocm"
    _make_executable(rocm_root / "bin/hipconfig", "#!/bin/sh\necho rocm\n")
    cwd_dir = tmp_path / "cwd"
    _make_executable(cwd_dir / "hipconfig", "#!/bin/sh\necho hijacked\n")
    monkeypatch.chdir(cwd_dir)
    # When: Rust native ROCm lookup inspects PATH=:<rocm>/bin vs <rocm>/bin.
    # Then: leading empty/relative PATH entries are rejected while clean absolute PATH succeeds.
    with pytest.raises(ValueError, match="empty or relative entry"):
        rust_native_inputs._configured_rocm_root(
            {"ROCM_PATH": rocm_root.as_posix(), "PATH": f":{rocm_root / 'bin'}"},
            rust_native_inputs.DEFAULT_NATIVE_INPUT_POLICY,
        )
    assert (
        rust_native_inputs._configured_rocm_root(
            {"ROCM_PATH": rocm_root.as_posix(), "PATH": (rocm_root / "bin").as_posix()},
            rust_native_inputs.DEFAULT_NATIVE_INPUT_POLICY,
        )
        == rocm_root.resolve()
    )


def test_should_keep_frontdoor_inspection_python311_compatible_when_packages_are_absent(
    tmp_path: Path,
) -> None:
    # Given: a fresh checkout and a subprocess running entry.py list + doctor with -I (no installed
    # project packages) while recording every repository Python module loaded into sys.modules.
    registry = repository(tmp_path)
    probe_script = (
        "import json, runpy, sys\n"
        "from pathlib import Path\n"
        "repo = Path(sys.argv[1]).resolve()\n"
        "entry = sys.argv[2]\n"
        "sys.argv = [entry, *sys.argv[3:]]\n"
        "try:\n"
        "    runpy.run_path(entry, run_name='__main__')\n"
        "except SystemExit as exc:\n"
        "    code = exc.code if isinstance(exc.code, int) else 0\n"
        "else:\n"
        "    code = 0\n"
        "loaded = sorted({\n"
        "    str(Path(mod.__file__).resolve())\n"
        "    for mod in list(sys.modules.values())\n"
        "    if getattr(mod, '__file__', None)\n"
        "    and Path(mod.__file__).resolve().is_relative_to(repo)\n"
        "})\n"
        "sys.stderr.write('LOADED_MODULES=' + json.dumps(loaded) + '\\n')\n"
        "raise SystemExit(code)\n"
    )
    loaded_files: set[Path] = set()
    for subcommand, extra_args in (
        ("list", ["--engine", "rust_educational", "--json"]),
        ("doctor", ["--engine", "rust_educational", "--json"]),
    ):
        result = subprocess.run(
            [
                sys.executable,
                "-I",
                "-c",
                probe_script,
                str(ROOT),
                str(ROOT / "tools/quality/src/kamerton_build/entry.py"),
                subcommand,
                *extra_args,
                "--repository-root",
                str(registry.root),
            ],
            env={"PATH": os.environ.get("PATH", ""), "HOME": str(tmp_path)},
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        # When: structured JSON output and every loaded repository module are inspected.
        envelope = json.loads(result.stdout)
        assert envelope["command"] == subcommand
        if subcommand == "list":
            assert result.returncode == 0
            assert envelope["status"] == "success"
            assert envelope["data"]["engines"][0]["engine"] == "rust_educational"
        else:
            toolchains = envelope["data"]["toolchains"]
            assert any(row["family"] == "rust" for row in toolchains)
        marker = next(
            line for line in result.stderr.splitlines() if line.startswith("LOADED_MODULES=")
        )
        loaded_files.update(
            Path(item) for item in json.loads(marker.removeprefix("LOADED_MODULES="))
        )
    # Then: every module actually loaded by list/doctor (across all repo trees, not only
    # kamerton_build) parses cleanly under Python 3.11 grammar and never loads kamerton_smoke.
    assert loaded_files
    assert not any("kamerton_smoke" in path.parts for path in loaded_files)
    for source in sorted(loaded_files):
        ast.parse(source.read_text(encoding="utf-8"), filename=str(source), feature_version=(3, 11))
