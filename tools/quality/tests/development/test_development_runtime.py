"""Actual-observation wiring and ordinary baseline state; no runtime/coverage proof is mocked."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import cast

import pytest
from kamerton_quality import gate_registry
from kamerton_quality.coverage_cpp import coverage_cpp_input
from kamerton_quality.coverage_execution import coverage_execution_commands
from kamerton_quality.coverage_rust import coverage_rust_input
from kamerton_quality.development import development_runtime as runtime
from kamerton_quality.language_verification.tool_versions import gpu_identity, version_commands
from kamerton_quality.registry_values import RegistryError, load_json_object

_COMMIT = "a" * 40
_TREE = "b" * 40
_IDENTITY = runtime.RuntimeIdentity("sha256:" + "1" * 64, {"python": "3.14"}, "kernel", "firmware")


def test_should_observe_installed_distribution_metadata_when_python_runtime_is_selected(
    tmp_path: Path,
) -> None:
    # Given: The running registered test interpreter, without imports of GPU packages.
    # When: Metadata-only observation inspects its actual installed distributions.
    observed = runtime._python_inventory(tmp_path, sys.executable)
    # Then: Python and pytest are actual observations, not values copied from source pins.
    assert observed["python"]
    assert any(
        row[0].lower() == "pytest" for row in cast(list[list[str]], observed["distributions"])
    )


@pytest.mark.parametrize(
    "failure",
    ("missing", "timeout", "malformed"),
    ids=("missing-runtime", "bounded-timeout", "malformed-metadata"),
)
def test_should_force_full_fallback_when_runtime_observation_is_unavailable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    # Given: One ordinary host/metadata observation fails, without any installation fallback.
    def unavailable(*_args: object) -> str:
        if failure == "timeout":
            raise subprocess.TimeoutExpired("rpm", 30)
        if failure == "malformed":
            raise ValueError("bad distribution metadata")
        raise FileNotFoundError("missing selected runtime")

    monkeypatch.setattr(runtime, "_probe", unavailable)
    # When: Selection requests a fresh current observation.
    observed = runtime.observe_runtime(tmp_path, ())
    # Then: Unknown identity is explicitly unavailable, never a reusable assumed identity.
    assert observed is None


def test_should_bind_firmware_and_vbios_when_sysfs_gpu_observations_change(tmp_path: Path) -> None:
    # Given: Actual sysfs-style metadata with one firmware entry and two VBIOS fields.
    device = tmp_path / "card1/device"
    (device / "fw_version").mkdir(parents=True)
    for path in (device / "vbios_version", device / "vbios_build", device / "fw_version/mec"):
        path.write_text("observed-v1")
    before = gpu_identity(tmp_path)
    # When: One observed firmware value changes while other fields remain identical.
    (device / "fw_version/mec").write_text("observed-v2")
    # Then: The host driver identity changes; it is not inferred from userspace ROCm versions.
    assert before != gpu_identity(tmp_path)


def test_should_keep_virtual_environment_scope_when_registered_command_changes_directory(
    tmp_path: Path,
) -> None:
    # Given: A registered env -C command selects a virtual-environment Python symlink.
    interpreter = tmp_path / ".venv/bin/python"
    interpreter.parent.mkdir(parents=True)
    interpreter.symlink_to(sys.executable)
    (tmp_path / "src/python").mkdir(parents=True)
    raw = (
        "env",
        "-C",
        "src/python",
        "PYTHONNOUSERSITE=1",
        "../../.venv/bin/python",
        "-m",
        "pytest",
    )
    # When: Observation unwraps the command and resolves only interpreter parent directories.
    cwd, argv = runtime._command(tmp_path, raw)
    label, selected = runtime._python_host(tmp_path, cwd, argv[0])
    # Then: The venv entrypoint, not its base interpreter, determines installed package metadata.
    assert label == ".venv/bin/python"
    assert selected == interpreter


def test_should_make_environment_fingerprint_order_independent_when_rpm_census_is_reordered(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: Equal observed package sets, actual-version seams and nonempty firmware metadata.
    monkeypatch.setattr(runtime, "_registered_commands", lambda *_args: ())
    monkeypatch.setattr(runtime, "_tools_and_python", lambda *_args: {"python": "3.14"})
    monkeypatch.setattr(runtime, "_gpu_identity", lambda: "firmware")
    monkeypatch.setattr(runtime, "_rocm_version", lambda _root: "observed-rocm")
    monkeypatch.setattr(runtime, "_probe", lambda *_args: "z-1-1.x86_64\na-1-1.x86_64")
    before = runtime.observe_runtime(tmp_path, ())
    # When: RPM enumerates those same packages in another order.
    monkeypatch.setattr(runtime, "_probe", lambda *_args: "a-1-1.x86_64\nz-1-1.x86_64")
    # Then: Ordering does not invent an environment change; actual content remains bound.
    assert before is not None
    assert before == runtime.observe_runtime(tmp_path, ())
    assert before.reusable()
    assert not before.unbound_inputs


def test_should_refuse_unknown_registered_host_when_version_probe_has_no_existing_mapping() -> None:
    # Given: A new registered executable outside the existing selected-runtime mappings.
    # When: Metadata observation attempts to find its version invocation.
    # Then: Selection cannot silently retain earlier PASS evidence for an unobserved runtime.
    with pytest.raises(RegistryError, match="unmapped registered runtime"):
        version_commands(("unmapped-host", "check"))


def test_should_observe_node_version_when_registered_wasm_gate_uses_node() -> None:
    # Given: the WebAssembly shell's ordinary registered Node test command.
    command = ("node", "--test", "src/rust/educational/wasm/test/shell.test.mjs")
    # When: runtime observation selects metadata without executing the tests.
    probes = version_commands(command)
    # Then: Node is recorded from its actual version query rather than left unobserved.
    assert probes == (("node", "--version"),)


def test_should_observe_make_version_when_registered_mojo_gates_select_make() -> None:
    # Given: The actual registered make -f rows include recipe variables and named targets.
    root = Path(__file__).resolve().parents[4]
    components = gate_registry.load_quality_components(root / "spec/quality-gates.json", root)
    mojo = next(component for component in components if component.component_id == "mojo")
    commands = tuple(
        command for rows in mojo.gates.values() for command in rows if command[0] == "make"
    )
    # When: Metadata observation selects version probes without executing any build target.
    probes = tuple(version_commands(command) for command in commands)
    # Then: Every registered make invocation observes only its ordinary runtime version.
    assert commands
    assert all(probe == (("make", "--version"),) for probe in probes)


def test_should_probe_selected_rustfmt_when_registered_row_uses_rustup_run() -> None:
    # Given: The existing vendor-format row selects rustfmt through a pinned rustup toolchain.
    argv = ("rustup", "run", "1.98.1", "rustfmt", "--check", "vendor/input.rs")
    # When: Observation maps that row to read-only version commands.
    # Then: It observes the selected formatter, not a PATH-default formatter from another pin.
    assert version_commands(argv) == (
        ("rustup", "--version"),
        ("rustfmt", "+1.98.1", "--version"),
    )


def test_should_observe_only_selected_cargo_subcommands_when_coverage_uses_nightly() -> None:
    # Given: Coverage uses cargo llvm-cov, not nightly clippy or rustfmt components.
    argv = ("cargo", "+nightly-selected", "llvm-cov", "--no-report")
    # When: Selected runtime versions are mapped before bounded read-only observations.
    # Then: Unused formatter/linter components do not create a false missing-runtime fallback.
    assert version_commands(argv) == (
        ("cargo", "+nightly-selected", "--version"),
        ("rustc", "+nightly-selected", "-vV"),
    )


def test_should_include_generated_coverage_hosts_when_existing_command_discovery_adds_them(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: The existing executor derives native commands beyond the literal execution rows.
    monkeypatch.setattr(runtime, "load_json_object", lambda _path: {"execution": {"commands": []}})
    monkeypatch.setattr(runtime, "load_engine_ids", lambda *_args, **_kwargs: ())
    native = ("cargo", "+nightly-selected", "llvm-cov", "--no-report")
    monkeypatch.setattr(
        coverage_execution_commands,
        "_active_commands",
        lambda *_args, **_kwargs: ({"argv": native},),
    )
    # When: Runtime observation discovers registered execution hosts through that SAME helper.
    observed = runtime._registered_commands(tmp_path, ())
    # Then: Derived coverage runtimes are observed; only inspecting literal rows would miss them.
    assert observed == (native,)


def test_should_include_native_diagnostic_commands_when_registered_collection_selects_them() -> (
    None
):
    # Given: The installed coverage decision and registry admit native diagnostic collection.
    root = Path(__file__).resolve().parents[4]
    components = gate_registry.load_quality_components(root / "spec/quality-gates.json", root)
    identifiers = tuple(component.component_id for component in components)
    assert "hardware_limits_native" in identifiers
    execution = cast(
        dict[str, object],
        load_json_object(root / "spec/decisions/COV-001.json")["execution"],
    )
    commands = coverage_execution_commands._active_commands(
        execution,
        gate_registry.load_engine_ids(root / "spec/engines.json", repository_root=root),
        coverage_rust_input.is_active(identifiers),
        coverage_cpp_input.is_active(identifiers),
        diagnostics_active=True,
    )

    # When: Metadata-only runtime discovery selects its registered command inventory.
    observed = runtime._registered_commands(root, components)

    # Then: It observes exactly the collector's active commands plus the ordinary gates.
    diagnostics = {
        command["id"] for command in commands if str(command["id"]).startswith("hardware_limits_")
    }
    assert diagnostics == set(coverage_cpp_input.CPP_DIAGNOSTIC_COMMAND_IDS)
    expected = {tuple(cast(list[str], command["argv"])) for command in commands}
    expected.update(
        command for component in components for rows in component.gates.values() for command in rows
    )
    assert set(observed) == expected


def test_should_record_sdk_version_file_when_rocm_is_a_standard_install(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: A standard (not wheel-installed) ROCm root that ROCM_PATH selects.
    sdk = tmp_path / "rocm"
    (sdk / ".info").mkdir(parents=True)
    (sdk / ".info" / "version").write_text("6.4.1-120\n", encoding="utf-8")
    monkeypatch.setenv("ROCM_PATH", str(sdk))
    # When: The development runtime records the ROCm version.
    recorded = runtime._rocm_version(tmp_path)
    # Then: The SDK's own version file is recorded, without any package inventory.
    assert json.loads(recorded) == {"sdk_version": "6.4.1-120"}


def test_should_record_package_versions_too_when_rocm_is_a_wheel_install(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: A wheel-installed SDK inside an environment's site-packages, with its version file.
    sdk = tmp_path / "env/lib/python3.12/site-packages/_rocm_sdk_devel"
    (sdk / ".info").mkdir(parents=True)
    (sdk / ".info" / "version").write_text("10.1.0\n", encoding="utf-8")
    monkeypatch.setenv("ROCM_PATH", str(sdk))
    asked: list[str] = []

    def inventory(_root: Path, executable: str) -> dict[str, object]:
        asked.append(executable)
        names = ("rocm", "rocm-sdk-core", "rocm-sdk-devel", "rocm-sdk-libraries")
        return {"python": "3.12.0", "distributions": [[name, "10.1.0"] for name in names]}

    monkeypatch.setattr(runtime, "_python_inventory", inventory)
    # When: The development runtime records the ROCm version.
    recorded = json.loads(runtime._rocm_version(tmp_path))
    # Then: Both the version file and the installing environment's ROCm packages are recorded.
    assert asked == [str(tmp_path / "env/bin/python")]
    assert recorded["sdk_version"] == "10.1.0"
    assert recorded["distributions"]["rocm-sdk-core"] == "10.1.0"


def test_should_leave_rocm_unrecorded_when_the_sdk_has_no_version_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: A ROCm root without .info/version.
    sdk = tmp_path / "rocm"
    sdk.mkdir()
    monkeypatch.setenv("ROCM_PATH", str(sdk))
    # When: the ROCm version is read.
    # Then: no version is invented, so the ROCm languages keep rerunning as before.
    assert runtime._rocm_version(tmp_path) == ""
