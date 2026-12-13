"""Live boundary proof executes authored KATs before inspecting actual module loads."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[3]
_PROBE = Path(__file__).with_name("binary32_probe.py")


def _run(violation: str | None = None) -> subprocess.CompletedProcess[str]:
    spec = importlib.util.find_spec("mpmath")
    assert spec is not None and spec.origin is not None
    dependency = Path(spec.origin).resolve().parent.parent
    command = [sys.executable, "-I", "-S", "-B", str(_PROBE), str(_ROOT), str(dependency)]
    if violation is not None:
        command += ["--violation", violation]
    return subprocess.run(command, capture_output=True, text=True, check=False, timeout=120)


def test_should_load_only_approved_modules_when_real_scalar_known_answers_execute() -> None:
    # Given: a fresh interpreter without site hooks, pytest, NumPy or preloaded project helpers.
    # When: actual RNG and binary32 methods execute the independently authored scalar corpora.
    result = _run()
    # Then: the post-execution closure is narrow and the executed corpus was not empty.
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["strict_math_rows"] > 0
    assert report["normal_rows"] > 0
    assert report["random_and_fused_kats"] == "passed"
    assert report["unexpected_external"] == []
    assert "kamerton_canonical.data_type.binary32" in report["project_modules"]


@pytest.mark.parametrize(
    "violation",
    ("numpy", "project", "data-type", "mpmath-version"),
    ids=("numpy", "other-project", "other-data-type", "unpinned-mpmath"),
)
def test_should_refuse_the_live_closure_when_an_unapproved_dependency_is_loaded(
    violation: str,
) -> None:
    # Given: the same real KAT path with one adjacent dependency/version defect.
    # When: the actual fresh-process boundary evaluates the defect after real calls.
    result = _run(violation)
    # Then: the successful arithmetic cannot conceal forbidden modules or a wrong version.
    assert result.returncode != 0
    assert (
        "AssertionError" in result.stderr
        or "canonical strict math requires mpmath" in result.stderr
    )
