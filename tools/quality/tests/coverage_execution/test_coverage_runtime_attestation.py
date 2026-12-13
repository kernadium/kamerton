"""Protected .NET runtime attestation and normalized build-receipt controls."""

from __future__ import annotations

import json
import os
import platform
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import cast

import pytest
from kamerton_quality.coverage_dotnet import coverage_dotnet, coverage_dotnet_build
from kamerton_quality.coverage_execution import coverage_environment

_INPUT_SHA256 = "a" * 64
_SDK_VERSION = "11.0.100"


@pytest.mark.parametrize(
    "builder",
    [
        pytest.param("build", id="native-build-child"),
        pytest.param("ordinary", id="ordinary-gate-child"),
    ],
)
@pytest.mark.parametrize(
    "telemetry",
    [
        pytest.param(("DOTNET_CLI_TELEMETRY_OPTOUT", "1", "0"), id="dotnet-optout"),
        pytest.param(("MODULAR_TELEMETRY_ENABLED", "false", "true"), id="mojo-sdk-optout"),
        pytest.param(("MAX_SERVE_DISABLE_TELEMETRY", "1", "0"), id="max-optout"),
        pytest.param(
            ("DOTNET_CLI_WORKLOAD_UPDATE_NOTIFY_DISABLE", "true", "false"), id="dotnet-workload"
        ),
        pytest.param(
            ("DOTNET_SDK_VULNERABILITY_CHECK_DISABLE", "true", "false"), id="dotnet-vulnerability"
        ),
        pytest.param(("ORT_DISABLE_TELEMETRY", "1", "0"), id="onnx-runtime-optout"),
    ],
)
def test_should_keep_sdk_telemetry_disabled_when_closed_children_are_built(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    builder: str,
    telemetry: tuple[str, str, str],
) -> None:
    # Given: the actual coverage policy and a caller explicitly requesting telemetry
    variable, value, caller_value = telemetry
    source = Path(__file__).resolve().parents[4]
    execution = cast(
        Mapping[str, object],
        json.loads((source / "spec/decisions/COV-001.json").read_bytes())["execution"],
    )
    monkeypatch.setenv(variable, caller_value)

    # When: the native build or ordinary gate constructs its actual closed child
    if builder == "build":
        packages = tmp_path / "packages"
        packages.mkdir()
        observed = coverage_environment.build_closed_environment(tmp_path, execution, packages)
    else:
        observed = coverage_environment.closed_test_environment(tmp_path, execution, prepare=True)

    # Then: policy disables SDK telemetry without inheriting or mutating caller state
    assert observed.get(variable) == value
    assert os.environ[variable] == caller_value


def _seed_runtime(root: Path) -> None:
    (root / "global.json").write_text(
        json.dumps(
            {
                "sdk": {
                    "allowPrerelease": False,
                    "rollForward": "disable",
                    "version": _SDK_VERSION,
                }
            }
        ),
        encoding="utf-8",
    )


def test_should_record_host_platform_when_protected_dotnet_toolchain_matches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a protected SDK identity and deterministic Linux host metadata
    _seed_runtime(tmp_path)
    monkeypatch.setattr(platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda argv, **_kwargs: subprocess.CompletedProcess(
            argv, 0, stdout=f"{_SDK_VERSION}\n".encode(), stderr=b""
        ),
    )
    # When: runtime attestation inspects the matching toolchain
    host = coverage_environment.DotnetHost(Path("/trusted/dotnet"), 1, "b" * 64)
    observed = coverage_environment.runtime_attestation(
        tmp_path, {}, host, coverage_dotnet_build.RUNTIME_REQUIREMENTS
    )
    # Then: the attestation records normalized host platform fields
    assert observed == {
        "architecture": "x86_64",
        **coverage_dotnet_build.RUNTIME_REQUIREMENTS,
        "operating_system": "linux",
    }


def test_should_not_query_distribution_metadata_when_toolchain_matches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a matching protected toolchain and a forbidden distribution query
    _seed_runtime(tmp_path)

    def forbidden_release_query() -> dict[str, str]:
        raise AssertionError("distribution metadata must not be queried")

    monkeypatch.setattr(platform, "freedesktop_os_release", forbidden_release_query)
    monkeypatch.setattr(platform, "machine", lambda: "aarch64")
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda argv, **_kwargs: subprocess.CompletedProcess(
            argv, 0, stdout=f"{_SDK_VERSION}\n".encode(), stderr=b""
        ),
    )
    # When: runtime attestation is collected
    observed = coverage_environment.runtime_attestation(
        tmp_path,
        {},
        coverage_environment.DotnetHost(Path("/trusted/dotnet"), 1, "b" * 64),
        coverage_dotnet_build.RUNTIME_REQUIREMENTS,
    )
    # Then: portable host fields are recorded without distribution metadata
    assert observed["architecture"] == "aarch64"
    assert "ci_image" not in observed


def _normalized_build_receipt() -> tuple[list[dict[str, object]], Mapping[str, object]]:
    commands = ({"argv": ["restore"]}, {"argv": ["build"]})
    artifacts: list[dict[str, object]] = [
        {"byte_count": 1, "path": path.as_posix(), "sha256": "b" * 64}
        for path in coverage_dotnet_build.consumed_paths(Path())
    ]
    receipt = coverage_dotnet_build.build_receipt_document(
        coverage_dotnet_build.BuildReceiptInputs(
            _INPUT_SHA256,
            commands,
            (0, 0),
            artifacts,
            85,
            coverage_dotnet_build.RUNTIME_ATTESTATION_FIXTURE,
            {"byte_count": 1, "path": "/trusted/dotnet", "sha256": "c" * 64},
        )
    )
    return artifacts, receipt


def test_should_bind_runtime_when_build_receipt_is_normalized() -> None:
    # Given: a normalized build receipt with protected runtime identity
    artifacts, receipt = _normalized_build_receipt()
    # When: the receipt and its runtime variants are validated
    coverage_dotnet_build.validate_receipt(receipt, _INPUT_SHA256, artifacts)
    # Then: matching runtime data is bound while missing or changed identity is rejected
    assert receipt["runtime"] == coverage_dotnet_build.RUNTIME_ATTESTATION_FIXTURE
    for runtime in (
        None,
        {**coverage_dotnet_build.RUNTIME_ATTESTATION_FIXTURE, "dotnet_version": "0.0.0"},
    ):
        changed = dict(receipt)
        if runtime is None:
            changed.pop("runtime")
        else:
            changed["runtime"] = runtime
        with pytest.raises(coverage_dotnet_build.DotnetBuildError):
            coverage_dotnet_build.validate_receipt(changed, _INPUT_SHA256, artifacts)
    recorded_elsewhere = {
        **coverage_dotnet_build.RUNTIME_ATTESTATION_FIXTURE,
        "architecture": "aarch64",
    }
    coverage_dotnet_build.validate_receipt(
        {**receipt, "runtime": recorded_elsewhere}, _INPUT_SHA256, artifacts
    )


def test_should_reject_receipt_digest_when_sha256_is_nonhex() -> None:
    # Given: a build receipt containing a nonhex artifact digest
    artifacts, receipt = _normalized_build_receipt()
    changed = [*artifacts]
    changed[0] = {**changed[0], "sha256": "z" * 64}
    receipt = {**receipt, "artifacts": changed}
    # When: the altered receipt is validated
    with pytest.raises(coverage_dotnet_build.DotnetBuildError):
        # Then: digest syntax validation rejects the artifact binding
        coverage_dotnet_build.validate_receipt(receipt, _INPUT_SHA256, changed)


def test_should_reject_prior_receipt_when_same_input_has_changed_build() -> None:
    # Given: current and prior receipts for one input with different restore commands
    current = {
        "artifacts": [{"path": "current"}],
        "build": {"argv": ["build"], "observed_exit": 0},
        "prebuild_input_sha256": _INPUT_SHA256,
        "restore": {"argv": ["restore"], "observed_exit": 0},
        "schema": "kamerton.coverage-dotnet-build-receipt/v1",
    }
    prior = {**current, "restore": {"argv": ["forged"], "observed_exit": 0}}
    # When: portable receipt equality is required
    with pytest.raises(
        coverage_dotnet_build.DotnetBuildNondeterministicError,
        match="normalized build receipts differ",
    ):
        # Then: the changed build identity is rejected as nondeterministic
        coverage_dotnet_build.require_portable_equal(prior, current)


@pytest.mark.parametrize(
    "mutation",
    ("global-pin", "dotnet-version", "msbuild-version"),
    ids=("global-sdk-pin", "dotnet-sdk-version", "msbuild-version"),
)
def test_should_reject_runtime_when_protected_identity_differs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str
) -> None:
    # Given: a protected runtime with one mutated SDK identity surface
    _seed_runtime(tmp_path)
    if mutation == "global-pin":
        (tmp_path / "global.json").write_text('{"sdk":{}}', encoding="utf-8")
    monkeypatch.setattr(platform, "machine", lambda: "x86_64")

    def observed(argv: tuple[str, ...], **_kwargs: object) -> subprocess.CompletedProcess[bytes]:
        changed = mutation == "dotnet-version" and "--version" in argv
        changed = changed or (mutation == "msbuild-version" and "msbuild" in argv)
        version = "0.0.0" if changed else _SDK_VERSION
        return subprocess.CompletedProcess(argv, 0, stdout=f"{version}\n".encode(), stderr=b"")

    monkeypatch.setattr(subprocess, "run", observed)
    # When: runtime attestation validates the mutated toolchain
    with pytest.raises(coverage_dotnet.DotnetToolVersionError, match="COV001_DOTNET_TOOL_VERSION"):
        # Then: protected identity drift is rejected
        coverage_environment.runtime_attestation(
            tmp_path,
            {},
            coverage_environment.DotnetHost(Path("/trusted/dotnet"), 1, "b" * 64),
            coverage_dotnet_build.RUNTIME_REQUIREMENTS,
        )
