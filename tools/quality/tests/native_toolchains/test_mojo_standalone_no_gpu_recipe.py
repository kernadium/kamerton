"""Negative controls for standalone CPU Mojo no-accelerator masking and target probe checks."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[4]
_SOURCE = _ROOT / "tools/quality/src/kamerton_build/adapters/mojo_source_inputs.py"
_SPEC = importlib.util.spec_from_file_location("mojo_build_metadata_standalone_cpu", _SOURCE)
assert _SPEC is not None and _SPEC.loader is not None
_METADATA = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_METADATA)


@pytest.mark.parametrize(
    ("target_file", "old_text", "new_text", "expected_match"),
    [
        pytest.param(
            "src/mojo/Makefile",
            "override export ROCR_VISIBLE_DEVICES := -1\n",
            "",
            "standalone CPU build configuration",
            id="missing-rocr-override-export",
        ),
        pytest.param(
            "src/mojo/Makefile",
            "override export HIP_VISIBLE_DEVICES := -1\n",
            "",
            "standalone CPU build configuration",
            id="missing-hip-override-export",
        ),
        pytest.param(
            "src/mojo/Makefile",
            "override export CUDA_VISIBLE_DEVICES :=\n",
            "",
            "standalone CPU build configuration",
            id="missing-cuda-override-export",
        ),
        pytest.param(
            "src/mojo/Makefile",
            "--print-effective-target $(NATIVE_ENTRY_POINT) 2>&1",
            "--print-effective-target $(NATIVE_ENTRY_POINT)",
            "effective-target probe",
            id="probe-drops-stderr-capture",
        ),
        pytest.param(
            "src/mojo/Makefile",
            "--target-triple",
            "--target-cpu",
            "effective-target probe",
            id="probe-drops-target-triple-requirement",
        ),
        pytest.param(
            "src/mojo/Makefile",
            "grep -Fq -- '--target-accelerator'",
            "grep -Fq -- '--target-none'",
            "effective-target probe",
            id="probe-drops-accelerator-rejection",
        ),
        pytest.param(
            "src/mojo/quality-gates.mk",
            '$(MOJO_STANDALONE_NO_GPU_ENV) "$(MOJO)" build '
            "$(MOJO_CPU_TARGET_FLAGS) $(MOJO_WERROR_FLAGS)",
            '"$(MOJO)" build $(MOJO_CPU_TARGET_FLAGS) $(MOJO_WERROR_FLAGS)',
            "linker or output",
            id="build-cpu-drops-no-gpu-prefix",
        ),
        pytest.param(
            "src/mojo/quality-gates.mk",
            '$(MOJO_STANDALONE_NO_GPU_ENV) "$(MOJO)" build '
            "$(MOJO_CPU_TARGET_FLAGS) --emit llvm-bitcode",
            '"$(MOJO)" build $(MOJO_CPU_TARGET_FLAGS) --emit llvm-bitcode',
            "typecheck no-accelerator prefix",
            id="typecheck-cpu-drops-no-gpu-prefix",
        ),
    ],
)
def test_should_refuse_standalone_cpu_recipe_when_no_gpu_mask_or_probe_is_weakened(
    tmp_path: Path,
    target_file: str,
    old_text: str,
    new_text: str,
    expected_match: str,
) -> None:
    # Given: isolated copies of the Mojo Makefile and quality-gates.mk with one planted mutation.
    for rel in ("src/mojo/Makefile", "src/mojo/quality-gates.mk"):
        dest = tmp_path / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        text = (_ROOT / rel).read_text(encoding="utf-8")
        if rel == target_file:
            assert old_text in text
            text = text.replace(old_text, new_text, 1)
        dest.write_text(text, encoding="utf-8")
    # When: standalone recipe verification inspects the mutated build files.
    with pytest.raises(ValueError) as exc_info:
        _METADATA.verify_standalone_cpu_recipe(tmp_path)
    # Then: verification fails closed with the expected missing-guard error.
    assert expected_match in str(exc_info.value)
