"""Pin-drift and policy checks for CPU Containerfiles."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from kamerton_build.prerequisites import container_pins

from tools.quality.tests.build_frontdoor.build_frontdoor_support import ROOT


def _copy_containerfile(
    tmp_path: Path, filename: str = "fedora-45-cpu.Containerfile"
) -> tuple[Path, container_pins.RepositoryToolPins]:
    pins = container_pins.read_repository_pins(ROOT)
    destination = tmp_path / filename
    shutil.copyfile(ROOT / "containers" / filename, destination)
    return destination, pins


def test_should_match_all_repository_pins_when_live_containerfiles_are_checked() -> None:
    # Given: the live repository pins and both Fedora and Ubuntu CPU Containerfiles.
    # When: check_container_files verifies every Containerfile against live pin files.
    errors = container_pins.check_container_files(ROOT)
    # Then: every tool pin, telemetry opt-out, Rust inventory, browser policy, and check passes.
    assert errors == []


@pytest.mark.parametrize(
    ("pin_name", "old_fragment", "new_fragment"),
    [
        pytest.param("PYTHON_MINOR", "PYTHON_MINOR=3.14", "PYTHON_MINOR=3.13", id="python-drift"),
        pytest.param(
            "PYTHON_VERSION",
            "PYTHON_VERSION=3.14.10",
            "PYTHON_VERSION=3.14.11",
            id="python-patch-drift",
        ),
        pytest.param(
            "NODE_VERSION", "NODE_VERSION=26.14.0", "NODE_VERSION=26.13.0", id="node-drift"
        ),
        pytest.param(
            "DOTNET_SDK_VERSION",
            "DOTNET_SDK_VERSION=11.0.100",
            "DOTNET_SDK_VERSION=10.0.100",
            id="dotnet-drift",
        ),
        pytest.param(
            "RUST_VERSION", "RUST_VERSION=1.100.1", "RUST_VERSION=1.99.0", id="rust-drift"
        ),
        pytest.param(
            "JULIA_VERSION", "JULIA_VERSION=1.13.4", "JULIA_VERSION=1.12.0", id="julia-drift"
        ),
        pytest.param("MAX_VERSION", "MAX_VERSION=26.7.0", "MAX_VERSION=26.6.0", id="max-drift"),
        pytest.param("MOJO_VERSION", "MOJO_VERSION=1.2.0", "MOJO_VERSION=1.1.0", id="mojo-drift"),
        pytest.param(
            "MBLACK_VERSION", "MBLACK_VERSION=26.7.0", "MBLACK_VERSION=26.6.0", id="mblack-drift"
        ),
    ],
)
def test_should_fail_when_any_containerfile_tool_pin_drifts(
    tmp_path: Path,
    pin_name: str,
    old_fragment: str,
    new_fragment: str,
) -> None:
    # Given: a Containerfile copy with one drifted tool version pin.
    containerfile, pins = _copy_containerfile(tmp_path)
    original = containerfile.read_text(encoding="utf-8")
    assert old_fragment in original
    containerfile.write_text(original.replace(old_fragment, new_fragment, 1), encoding="utf-8")
    # When: verify_containerfile checks the mutated Containerfile.
    errors = container_pins.verify_containerfile(containerfile, pins)
    # Then: the drift is caught and reported by exact ARG name.
    assert any(f"ARG {pin_name}" in item for item in errors)


@pytest.mark.parametrize(
    ("filename", "mutation", "expected_fragment"),
    [
        pytest.param(
            "fedora-45-cpu.Containerfile",
            ("MODULAR_TELEMETRY_ENABLED=false", "MODULAR_TELEMETRY_ENABLED=true"),
            "MODULAR_TELEMETRY_ENABLED",
            id="wrong-modular-telemetry-value",
        ),
        pytest.param(
            "fedora-45-cpu.Containerfile",
            ("ORT_DISABLE_TELEMETRY=1 \\\n", ""),
            "ORT_DISABLE_TELEMETRY",
            id="missing-telemetry-switch",
        ),
        pytest.param(
            "fedora-45-cpu.Containerfile",
            ("WORKDIR /workspace", "COPY . /workspace\nWORKDIR /workspace"),
            "forbidden COPY",
            id="baked-in-repo-copy",
        ),
        pytest.param(
            "fedora-45-cpu.Containerfile",
            (
                "WORKDIR /workspace",
                "RUN --mount=type=bind,source=.,target=/src true\nWORKDIR /workspace",
            ),
            "--mount=type=bind",
            id="bind-mount-repo-injection",
        ),
        pytest.param(
            "fedora-45-cpu.Containerfile",
            (
                "WORKDIR /workspace",
                "RUN git clone https://example.com/repo.git /tmp/r\nWORKDIR /workspace",
            ),
            "git clone",
            id="git-clone-in-image",
        ),
        pytest.param(
            "fedora-45-cpu.Containerfile",
            ("LANG=C.UTF-8", "CARGO_HOME=/opt/cargo \\\n    LANG=C.UTF-8"),
            "must not preset CARGO_HOME",
            id="preset-cargo-home",
        ),
        pytest.param(
            "fedora-45-cpu.Containerfile",
            (
                'tarball="node-v${NODE_VERSION}-linux-x64.tar.xz"',
                'tarball="node-v26.13.0-linux-x64.tar.xz"',
            ),
            "hard-codes NODE_VERSION='26.13.0'",
            id="substituted-node-literal-with-matching-arg",
        ),
        pytest.param(
            "fedora-45-cpu.Containerfile",
            ("mojo==${MOJO_VERSION} --hash=sha256:", "mojo==1.1.0 --hash=sha256:"),
            "hard-codes MOJO_VERSION='1.1.0'",
            id="substituted-mojo-literal-with-matching-arg",
        ),
        pytest.param(
            "fedora-45-cpu.Containerfile",
            (
                'browser_ver="$(chromium-browser --version)"',
                'browser_ver="$(chromium --version)"',
            ),
            "chromium-browser --version",
            id="fedora-wrong-chromium-binary-name",
        ),
        pytest.param(
            "fedora-45-cpu.Containerfile",
            ("--require-hashes ", ""),
            "--require-hashes",
            id="unhashed-pip-install",
        ),
        pytest.param(
            "fedora-45-cpu.Containerfile",
            ("        chromium \\\n", ""),
            "native Fedora chromium",
            id="removed-fedora-chromium",
        ),
        pytest.param(
            "fedora-45-cpu.Containerfile",
            (
                '    && /root/.cargo/bin/rustup target add --toolchain "${RUST_VERSION}" \\\n'
                "        x86_64-unknown-linux-gnu wasm32-unknown-unknown",
                "    # rustup target add x86_64-unknown-linux-gnu wasm32-unknown-unknown",
            ),
            "wasm32-unknown-unknown",
            id="commented-out-rust-target-install",
        ),
        pytest.param(
            "ubuntu-24.04-cpu.Containerfile",
            ("Signed-By: /etc/apt/keyrings/google-chrome.gpg", "Trusted: yes"),
            "Signed-By",
            id="ubuntu-unscoped-google-key",
        ),
        pytest.param(
            "ubuntu-24.04-cpu.Containerfile",
            ('"MetricsReportingEnabled": false', '"MetricsReportingEnabled": true'),
            "MetricsReportingEnabled",
            id="ubuntu-chrome-telemetry-not-disabled",
        ),
        pytest.param(
            "fedora-45-cpu.Containerfile",
            (
                "ARG MBLACK_CLI_VERSION=0.2.dev2",
                "ARG MBLACK_CLI_VERSION=0.2.dev2\nARG CHROMIUM_MIN_MAJOR=157",
            ),
            "forbidden ARG CHROMIUM_MIN_MAJOR",
            id="fedora-duplicated-browser-floor-arg",
        ),
        pytest.param(
            "ubuntu-24.04-cpu.Containerfile",
            ("RUN set -eu \\", "RUN set -euo pipefail \\"),
            "pipefail",
            id="ubuntu-dash-incompatible-pipefail",
        ),
        pytest.param(
            "ubuntu-24.04-cpu.Containerfile",
            (
                "UV_PYTHON_INSTALL_DIR=/opt/python "
                'uv python find --managed-python "${PYTHON_VERSION}"',
                'uv python find --install-dir /opt/python "${PYTHON_VERSION}"',
            ),
            "--install-dir",
            id="ubuntu-invalid-uv-python-find-flag",
        ),
        pytest.param(
            "ubuntu-24.04-cpu.Containerfile",
            (
                'uv python install "${PYTHON_VERSION}"',
                'uv python install "${PYTHON_MINOR}"',
            ),
            'uv python install "${PYTHON_VERSION}"',
            id="ubuntu-unpinned-uv-python-install",
        ),
        pytest.param(
            "ubuntu-24.04-cpu.Containerfile",
            (
                'uv python install "${PYTHON_VERSION}"',
                "uv python install 3.14.11",
            ),
            "hard-codes PYTHON_VERSION='3.14.11'",
            id="ubuntu-substituted-uv-python-literal",
        ),
        pytest.param(
            "ubuntu-24.04-cpu.Containerfile",
            (
                '    && test "$("$py_bin" --version)" = "Python ${PYTHON_VERSION}" \\\n',
                "",
            ),
            'test "$("$py_bin" --version)" = "Python ${PYTHON_VERSION}"',
            id="ubuntu-missing-uv-python-readback",
        ),
        pytest.param(
            "ubuntu-24.04-cpu.Containerfile",
            (
                'test "$("python${PYTHON_MINOR}" --version)" = "Python ${PYTHON_VERSION}"',
                'case "$("python${PYTHON_MINOR}" --version)" in '
                '"Python ${PYTHON_MINOR}."*) ;; esac',
            ),
            "PYTHON_VERSION",
            id="ubuntu-prefix-only-python-readback",
        ),
        pytest.param(
            "fedora-45-cpu.Containerfile",
            (
                'uv python install "${PYTHON_VERSION}"',
                'uv python install "${PYTHON_MINOR}"',
            ),
            'uv python install "${PYTHON_VERSION}"',
            id="fedora-unpinned-uv-python-install",
        ),
        pytest.param(
            "fedora-45-cpu.Containerfile",
            (
                'uv python install "${PYTHON_VERSION}"',
                "uv python install 3.14.11",
            ),
            "hard-codes PYTHON_VERSION='3.14.11'",
            id="fedora-substituted-uv-python-literal",
        ),
        pytest.param(
            "fedora-45-cpu.Containerfile",
            (
                '    && test "$("$py_bin" --version)" = "Python ${PYTHON_VERSION}" \\\n',
                "",
            ),
            'test "$("$py_bin" --version)" = "Python ${PYTHON_VERSION}"',
            id="fedora-missing-uv-python-readback",
        ),
        pytest.param(
            "fedora-45-cpu.Containerfile",
            (
                '    && test "$(command -v "python${PYTHON_MINOR}")" '
                '= "/usr/local/bin/python${PYTHON_MINOR}" \\\n',
                "",
            ),
            'command -v "python${PYTHON_MINOR}"',
            id="fedora-missing-python-path-check",
        ),
        pytest.param(
            "ubuntu-24.04-cpu.Containerfile",
            (
                '    && test "$(command -v "python${PYTHON_MINOR}")" '
                '= "/usr/local/bin/python${PYTHON_MINOR}" \\\n',
                "",
            ),
            'command -v "python${PYTHON_MINOR}"',
            id="ubuntu-missing-python-path-check",
        ),
        pytest.param(
            "fedora-45-cpu.Containerfile",
            ("        python3 \\\n", '        python3 \\\n        "python${PYTHON_MINOR}" \\\n'),
            "must install pinned CPython via uv",
            id="fedora-distro-python-minor-package",
        ),
        pytest.param(
            "fedora-45-cpu.Containerfile",
            (
                'test "$("python${PYTHON_MINOR}" --version)" = "Python ${PYTHON_VERSION}"',
                'case "$("python${PYTHON_MINOR}" --version)" in '
                '"Python ${PYTHON_MINOR}."*) ;; esac',
            ),
            "PYTHON_VERSION",
            id="fedora-prefix-only-python-readback",
        ),
        pytest.param(
            "ubuntu-24.04-cpu.Containerfile",
            (
                'browser_ver="$(google-chrome --version)"',
                'browser_ver="$(google-chrome --headless --dump-dom about:blank)"',
            ),
            "--headless",
            id="ubuntu-build-time-headless-chrome",
        ),
        pytest.param(
            "ubuntu-24.04-cpu.Containerfile",
            (
                'gpg --batch --export "${GOOGLE_CHROME_KEY_FPR}"',
                'gpg --dearmor < "${tmpdir}/google.pub"',
            ),
            "${GOOGLE_CHROME_KEY_FPR}",
            id="ubuntu-unpinned-google-signing-key",
        ),
        pytest.param(
            "ubuntu-24.04-cpu.Containerfile",
            (
                f"ARG GOOGLE_CHROME_KEY_FPR={container_pins.GOOGLE_CHROME_KEY_FPR}",
                "ARG GOOGLE_CHROME_KEY_FPR=0000000000000000000000000000000000000000",
            ),
            "ARG GOOGLE_CHROME_KEY_FPR",
            id="ubuntu-drifted-google-signing-key-fpr",
        ),
        pytest.param(
            "ubuntu-24.04-cpu.Containerfile",
            (
                "/etc/apt/sources.list.d/google-chrome*",
                "/etc/apt/sources.list.d/google-chrome.list",
            ),
            "post-install removal of all Google apt sources",
            id="ubuntu-leftover-google-chrome-sources",
        ),
        pytest.param(
            "ubuntu-24.04-cpu.Containerfile",
            (
                "        /etc/apt/keyrings/google-chrome.gpg \\\n",
                "",
            ),
            "post-install removal of all Google apt sources",
            id="ubuntu-leftover-google-chrome-keyring",
        ),
        pytest.param(
            "ubuntu-24.04-cpu.Containerfile",
            ('"UserFeedbackAllowed": false', '"FeedbackAllowed": false'),
            "FeedbackAllowed",
            id="ubuntu-unknown-chrome-policy-name",
        ),
        pytest.param(
            "fedora-45-cpu.Containerfile",
            ("    && printf '/usr/local/share/dotnet\\n' > /etc/dotnet/install_location\n", ""),
            "DOTNET_SDK_VERSION",
            id="fedora-missing-dotnet-install-location-write",
        ),
        pytest.param(
            "fedora-45-cpu.Containerfile",
            (
                "printf '/usr/local/share/dotnet\\n' > /etc/dotnet/install_location",
                "printf '/bogus\\n' > /etc/dotnet/install_location",
            ),
            "DOTNET_SDK_VERSION",
            id="fedora-wrong-dotnet-install-location-write",
        ),
        pytest.param(
            "fedora-45-cpu.Containerfile",
            (
                "printf '/usr/local/share/dotnet\\n' > /etc/dotnet/install_location",
                "printf '/usr/local/share/dotnet\\n' > /etc/dotnet/install_location.bak",
            ),
            "DOTNET_SDK_VERSION",
            id="fedora-wrong-dotnet-install-location-destination",
        ),
        pytest.param(
            "fedora-45-cpu.Containerfile",
            (
                '    && test "$(cat /etc/dotnet/install_location)" '
                '= "/usr/local/share/dotnet" \\\n',
                "",
            ),
            "DOTNET_SDK_VERSION",
            id="fedora-missing-dotnet-install-location-readback",
        ),
        pytest.param(
            "ubuntu-24.04-cpu.Containerfile",
            ("    && printf '/usr/local/share/dotnet\\n' > /etc/dotnet/install_location\n", ""),
            "DOTNET_SDK_VERSION",
            id="ubuntu-missing-dotnet-install-location-write",
        ),
        pytest.param(
            "ubuntu-24.04-cpu.Containerfile",
            (
                "printf '/usr/local/share/dotnet\\n' > /etc/dotnet/install_location",
                "printf '/bogus\\n' > /etc/dotnet/install_location",
            ),
            "DOTNET_SDK_VERSION",
            id="ubuntu-wrong-dotnet-install-location-write",
        ),
        pytest.param(
            "ubuntu-24.04-cpu.Containerfile",
            (
                "printf '/usr/local/share/dotnet\\n' > /etc/dotnet/install_location",
                "printf '/usr/local/share/dotnet\\n' > /etc/dotnet/install_location.bak",
            ),
            "DOTNET_SDK_VERSION",
            id="ubuntu-wrong-dotnet-install-location-destination",
        ),
        pytest.param(
            "ubuntu-24.04-cpu.Containerfile",
            (
                '    && test "$(cat /etc/dotnet/install_location)" '
                '= "/usr/local/share/dotnet" \\\n',
                "",
            ),
            "DOTNET_SDK_VERSION",
            id="ubuntu-missing-dotnet-install-location-readback",
        ),
    ],
)
def test_should_fail_when_containerfile_substitutes_installer_or_breaks_policy(
    tmp_path: Path,
    filename: str,
    mutation: tuple[str, str],
    expected_fragment: str,
) -> None:
    # Given: a Containerfile copy with matching ARG defaults but one mutated install/policy rule.
    containerfile, pins = _copy_containerfile(tmp_path, filename)
    original = containerfile.read_text(encoding="utf-8")
    old_text, new_text = mutation
    assert old_text in original
    containerfile.write_text(original.replace(old_text, new_text, 1), encoding="utf-8")
    # When: verify_containerfile validates the mutated Containerfile.
    errors = container_pins.verify_containerfile(containerfile, pins)
    # Then: the exact install substitution or policy defect is caught.
    assert any(expected_fragment in item for item in errors)


def test_should_fail_closed_when_frontdoor_pins_diverge_or_add_unclassified_tool() -> None:
    # Given: live spec/quality-gates.json and src/mojo/quality-gates.mk.
    quality_gates = json.loads((ROOT / "spec/quality-gates.json").read_bytes())
    # When: python's node pin disagrees with rust's node pin or a new tool pin is added.
    divergent = json.loads(json.dumps(quality_gates))
    divergent["frontdoor"]["families"]["python"]["tool_versions"]["node"] = "==25.0.0"
    with pytest.raises(ValueError, match="inconsistent"):
        container_pins._extract_frontdoor_pins(divergent)
    unclassified = json.loads(json.dumps(quality_gates))
    unclassified["frontdoor"]["families"]["rust"]["tool_versions"]["new-tool"] = "==1.0.0"
    with pytest.raises(ValueError, match="unclassified frontdoor tool pin"):
        container_pins._extract_frontdoor_pins(unclassified)
    unclassified_route = json.loads(json.dumps(quality_gates))
    unclassified_route["frontdoor"]["families"]["mojo"]["route_tool_versions"]["cpu"][
        "new-route-tool"
    ] = "==1.0.0"
    with pytest.raises(ValueError, match="unclassified frontdoor tool pin"):
        container_pins._extract_frontdoor_pins(unclassified_route)
    gpu_override = json.loads(json.dumps(quality_gates))
    gpu_override["frontdoor"]["families"]["mojo"]["route_tool_versions"]["gpu"] = {
        "mblack": "==9.9.9"
    }
    gpu_override["frontdoor"]["families"]["mojo"]["route_tool_version_reasons"]["gpu"] = {
        "mblack": "gpu-only test override"
    }
    expected_pins = container_pins._extract_frontdoor_pins(quality_gates)
    assert container_pins._extract_frontdoor_pins(gpu_override) == expected_pins
    # Then: mblack extraction ignores an earlier test "$$actual" added above its own target.
    mojo_gates = (ROOT / "src/mojo/quality-gates.mk").read_text(encoding="utf-8")
    prefixed = 'unrelated-rule:\n\t@test "$$actual" = "99.9.9"\n\n' + mojo_gates
    assert container_pins._extract_mblack_package_version(prefixed) == "26.7.0"
    with pytest.raises(ValueError, match="disagrees with"):
        container_pins._extract_builder_python_version(ROOT, "3.13")
