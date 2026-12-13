"""Triton admits exact allocation/stream interop, never framework-owned numerical work."""

from pathlib import Path

import pytest
from kamerton_quality.manual_core.manual_core import check_manual_core

from tools.quality.tests.manual_core.test_manual_core import (
    _EXPECTED_FAMILIES,
    _fixture,
    _write_source,
)


@pytest.mark.parametrize(
    ("logical_path", "source"),
    (
        pytest.param(
            "src/python/triton/src/kamerton_triton/kernels/matrix.py",
            "import torch\ndef multiply(left, right):\n    return torch.matmul(left, right)\n",
            id="direct-framework-matmul",
        ),
        pytest.param(
            "src/python/triton/src/kamerton_triton/kernels/matrix.py",
            "def multiply(left, right):\n    return left.matmul(right)\n",
            id="tensor-method-matmul",
        ),
        pytest.param(
            "src/python/triton/src/kamerton_triton/_internal/torch_backend.py",
            "import torch\nframework_matrix = torch.matmul\n",
            id="aliased-framework-matmul",
        ),
        pytest.param(
            "src/python/triton/src/kamerton_triton/kernels/matrix.py",
            "import torch\ndef retain(tensor):\n"
            "    tensor.record_stream(torch.cuda.current_stream(tensor.device))\n",
            id="stream-outside-exact-adapter",
        ),
        pytest.param(
            "src/python/triton/src/kamerton_triton/_internal/torch_backend.py",
            "import torch\ndef multiply(left, right):\n"
            "    left.record_stream(torch.cuda.current_stream(left.device))\n"
            "    return torch.matmul(left, right)\n",
            id="numerical-substitution-beside-stream-interop",
        ),
    ),
)
def test_should_report_triton_substitution_when_framework_boundary_is_exceeded(
    tmp_path: Path, logical_path: str, source: str
) -> None:
    # Given: framework math or direct stream use outside the exact interop adapter
    repository_root = _fixture((tmp_path / "repo").resolve())
    _write_source(repository_root, logical_path, source)
    # When: the Triton source firewall checks every call, not merely the stream query
    result = check_manual_core(repository_root)
    # Then: the dedicated substitution finding blocks it with the authenticated scope
    assert result.status == "blocked"
    assert result.scope_registry_sha256 is not None
    assert result.findings
    assert all(finding.rule_id == "MCORE_TRITON_SUBSTITUTION" for finding in result.findings)


def test_should_pass_when_triton_uses_torch_only_for_allocation(tmp_path: Path) -> None:
    # Given: a direct torch allocation in the exact engine adapter
    repository_root = _fixture((tmp_path / "repo").resolve())
    _write_source(
        repository_root,
        "src/python/triton/src/kamerton_triton/_internal/torch_backend.py",
        "import torch\ndef allocate():\n    return torch.empty((1,), device='cuda')\n",
    )
    # When: the Triton source firewall is checked
    result = check_manual_core(repository_root)
    # Then: allocation-only framework interop remains admitted
    assert result.status == "passed"
    assert result.family_ids == _EXPECTED_FAMILIES
    assert result.findings == ()


def test_should_pass_when_exact_triton_adapter_retains_storage_on_current_stream(
    tmp_path: Path,
) -> None:
    # Given: allocator lifetime registration in the exact framework-interop adapter
    repository_root = _fixture((tmp_path / "repo").resolve())
    _write_source(
        repository_root,
        "src/python/triton/src/kamerton_triton/_internal/torch_backend.py",
        "import torch\ndef retain(tensor):\n"
        "    tensor.record_stream(torch.cuda.current_stream(tensor.device))\n",
    )
    # When: the real Triton source firewall evaluates the current-stream query
    result = check_manual_core(repository_root)
    # Then: existing stream interop remains admitted without numerical delegation
    assert result.status == "passed"
    assert result.findings == ()
