"""Negative controls for uv-managed CPython integrity, Mojo venv binding, and Fedora RPM hygiene."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from kamerton_build.prerequisites import container_pins

from tools.quality.tests.build_frontdoor.build_frontdoor_support import ROOT


def _copy_containerfile(
    tmp_path: Path, filename: str
) -> tuple[Path, container_pins.RepositoryToolPins]:
    pins = container_pins.read_repository_pins(ROOT)
    destination = tmp_path / filename
    shutil.copyfile(ROOT / "containers" / filename, destination)
    return destination, pins


@pytest.mark.parametrize(
    ("filename", "old_text", "new_text", "expected_fragment"),
    [
        pytest.param(
            "fedora-45-cpu.Containerfile",
            '    && sha256sum --check "${tmpdir}/uv.sha256" \\\n',
            "",
            'sha256sum --check "${tmpdir}/uv.sha256"',
            id="fedora-missing-uv-sha256-check",
        ),
        pytest.param(
            "ubuntu-24.04-cpu.Containerfile",
            '    && sha256sum --check "${tmpdir}/uv.sha256" \\\n',
            "",
            'sha256sum --check "${tmpdir}/uv.sha256"',
            id="ubuntu-missing-uv-sha256-check",
        ),
        pytest.param(
            "fedora-45-cpu.Containerfile",
            '    && sha256sum --check "${tmpdir}/uv.sha256" \\\n'
            '    && tar -xzf "${tmpdir}/${tarball}" -C "${tmpdir}" \\\n',
            '    && tar -xzf "${tmpdir}/${tarball}" -C "${tmpdir}" \\\n'
            '    && sha256sum --check "${tmpdir}/uv.sha256" \\\n',
            "uv archive checksum verification must precede extraction",
            id="fedora-uv-sha256-after-extract",
        ),
        pytest.param(
            "ubuntu-24.04-cpu.Containerfile",
            '    && sha256sum --check "${tmpdir}/uv.sha256" \\\n'
            '    && tar -xzf "${tmpdir}/${tarball}" -C "${tmpdir}" \\\n',
            '    && tar -xzf "${tmpdir}/${tarball}" -C "${tmpdir}" \\\n'
            '    && sha256sum --check "${tmpdir}/uv.sha256" \\\n',
            "uv archive checksum verification must precede extraction",
            id="ubuntu-uv-sha256-after-extract",
        ),
        pytest.param(
            "fedora-45-cpu.Containerfile",
            '"python${PYTHON_MINOR}" -m venv /opt/venvs/mojo',
            "python3 -m venv /opt/venvs/mojo",
            '"python${PYTHON_MINOR}" -m venv /opt/venvs/mojo',
            id="fedora-system-python3-mojo-venv",
        ),
        pytest.param(
            "ubuntu-24.04-cpu.Containerfile",
            '"python${PYTHON_MINOR}" -m venv /opt/venvs/mojo',
            "python3 -m venv /opt/venvs/mojo",
            '"python${PYTHON_MINOR}" -m venv /opt/venvs/mojo',
            id="ubuntu-system-python3-mojo-venv",
        ),
        pytest.param(
            "fedora-45-cpu.Containerfile",
            "        python3 \\\n",
            "        python3 \\\n        python3.14 \\\n",
            "must install pinned CPython via uv",
            id="fedora-literal-python314-rpm",
        ),
        pytest.param(
            "fedora-45-cpu.Containerfile",
            "        python3 \\\n",
            "        python3 \\\n        python3.14-devel \\\n",
            "must install pinned CPython via uv",
            id="fedora-literal-python314-devel-rpm",
        ),
        pytest.param(
            "fedora-45-cpu.Containerfile",
            "        python3 \\\n",
            "        python3 \\\n        python${PYTHON_MINOR} \\\n",
            "must install pinned CPython via uv",
            id="fedora-unquoted-python-minor-rpm",
        ),
    ],
)
def test_should_refuse_uv_integrity_mojo_venv_or_fedora_rpm_regressions_when_checked(
    tmp_path: Path,
    filename: str,
    old_text: str,
    new_text: str,
    expected_fragment: str,
) -> None:
    # Given: a live Containerfile copy with one planted uv, Mojo venv, or Fedora RPM defect.
    containerfile, pins = _copy_containerfile(tmp_path, filename)
    original = containerfile.read_text(encoding="utf-8")
    assert old_text in original
    containerfile.write_text(original.replace(old_text, new_text, 1), encoding="utf-8")
    # When: verify_containerfile validates the mutated Containerfile.
    errors = container_pins.verify_containerfile(containerfile, pins)
    # Then: the planted regression is caught and reported explicitly.
    assert any(expected_fragment in item for item in errors)


@pytest.mark.parametrize(
    "filename",
    [
        pytest.param("fedora-45-cpu.Containerfile", id="fedora"),
        pytest.param("ubuntu-24.04-cpu.Containerfile", id="ubuntu"),
    ],
)
def test_should_refuse_mojo_venv_before_uv_python_symlink_when_reordered(
    tmp_path: Path,
    filename: str,
) -> None:
    # Given: a Containerfile where Mojo venv creation precedes the uv-managed python symlink.
    containerfile, pins = _copy_containerfile(tmp_path, filename)
    original = containerfile.read_text(encoding="utf-8")
    link_line = '    && ln -sf "$py_bin" "/usr/local/bin/python${PYTHON_MINOR}"\n'
    venv_line = '    && "python${PYTHON_MINOR}" -m venv /opt/venvs/mojo \\\n'
    assert link_line in original and venv_line in original
    swapped = original.replace(link_line, "").replace(
        venv_line, f"{venv_line}{link_line.rstrip()} \\\n", 1
    )
    containerfile.write_text(swapped, encoding="utf-8")
    # When: verify_containerfile checks instruction ordering.
    errors = container_pins.verify_containerfile(containerfile, pins)
    # Then: creating the Mojo venv before symlinking the pinned interpreter is refused.
    assert any("must precede Mojo venv creation" in item for item in errors)
