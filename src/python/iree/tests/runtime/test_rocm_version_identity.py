"""Host version-file controls, not physical ROCm route evidence."""

from pathlib import Path

import pytest

from kamerton_iree.kernels.errors import KernelError, KernelErrorCode
from kamerton_iree.kernels.execution_target import (
    HIP_TARGET,
    LOCAL_TASK_TARGET,
    ROCM_NOT_USED,
    _recorded_rocm_version,
)


@pytest.mark.parametrize(
    ("contents", "message"),
    (
        pytest.param(None, "absent", id="absent-file"),
        pytest.param(" \n", "empty", id="empty-file"),
    ),
)
def test_should_refuse_missing_version_identity_when_route_metadata_is_built(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    contents: str | None,
    message: str,
) -> None:
    # Given: an explicitly synthetic selected deployment with no usable version identity.
    monkeypatch.setenv("ROCM_PATH", str(tmp_path))
    version_file = tmp_path / ".info/version"
    version_file.parent.mkdir()
    if contents is not None:
        version_file.write_text(contents, encoding="utf-8")
    # When: the real metadata owner attempts to read that selected deployment file.
    with pytest.raises(KernelError, match=f"^ROCm version identity is {message}$") as caught:
        _recorded_rocm_version(HIP_TARGET)
    # Then: neither a placeholder nor ambient fallback can become physical-route identity.
    assert caught.value.code is KernelErrorCode.RUNTIME_FAILURE


def test_should_retain_selected_version_bytes_when_route_metadata_is_built(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Given: actual synthetic file bytes under an explicit root, not an executed ROCm route.
    version_file = tmp_path / ".info/version"
    version_file.parent.mkdir()
    version_file.write_text(" synthetic-version\n", encoding="utf-8")
    alias = tmp_path / "deployment-alias"
    alias.symlink_to(tmp_path, target_is_directory=True)
    monkeypatch.setenv("ROCM_PATH", str(alias))
    # When: the real selected-file parser reads it.
    observed = _recorded_rocm_version(HIP_TARGET)
    # Then: only that exact trimmed response is returned; it is not qualification evidence.
    assert observed == "synthetic-version"


def test_should_record_the_exact_marker_without_reading_rocm_when_the_cpu_route_is_built(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: any read of the ROCm deployment file fails the test.
    def read(path: Path, *, encoding: str) -> str:
        raise AssertionError(f"the CPU route read {path} ({encoding})")

    monkeypatch.setattr(Path, "read_text", read)
    monkeypatch.setenv("ROCM_PATH", "deliberately-invalid-relative-rocm")
    # When: the CPU route's metadata owner records its ROCm deployment version.
    observed = _recorded_rocm_version(LOCAL_TASK_TARGET)
    # Then: the route records the exact marker; it uses no ROCm deployment.
    assert observed == ROCM_NOT_USED == "not_used_by_local_task_route"
