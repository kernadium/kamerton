"""Given/When/Then contract: every python_triton Triton launch forbids implicit contraction.

NUMERICS-001 makes the executed contraction route evidence (invariants[7]). Without
the option, the pinned AMD backend resolves ``enable_fp_fusion`` from TRITON_DEFAULT_FP_FUSION,
default True. Triton's route is therefore fixed only if every JIT launch (a call on a subscripted
``*_kernel``) passes ``enable_fp_fusion=STRICT_ENABLE_FP_FUSION``. This static contract parses
every production source, holds the launch inventory exact in both directions, and proves the
scanner rejects a missing, literal or permissive keyword. The capability probes attest the
route from the compiled kernel's own metadata, never from the launch label.
"""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace
from typing import Final

import pytest

from kamerton_triton._internal import compile_policy
from kamerton_triton.engine.capability.capability_identity import CapabilitySnapshotError
from kamerton_triton.engine.capability.capability_probe import (
    STRICT_CONTRACTION_POLICY,
    _executed_probe,
)

_PACKAGE: Final = Path(__file__).resolve().parents[3] / "src"
_POLICY_NAME: Final = "STRICT_ENABLE_FP_FUSION"
# Exact launch inventory; a new launch site must be added here after it passes the policy.
_LAUNCHES: Final = {
    "kamerton_triton/_internal/capability_runtime.py": 5,
    "kamerton_triton/_internal/optimizer_reset_adapter.py": 7,
    "kamerton_triton/_internal/optimizer_step_adapter.py": 6,
    "kamerton_triton/kernels/_finite_scan.py": 2,
    "kamerton_triton/kernels/_nonfinite.py": 2,
    "kamerton_triton/kernels/activation/silu.py": 2,
    "kamerton_triton/kernels/activation/swiglu.py": 2,
    "kamerton_triton/kernels/dense/_strided_product.py": 2,
    "kamerton_triton/kernels/dense/dense.py": 1,
    "kamerton_triton/kernels/conversion/_tensor_conversion_provider.py": 2,
    "kamerton_triton/kernels/conversion/dtype_conversion.py": 1,
    "kamerton_triton/kernels/mean_squared_error/mean_squared_error.py": 3,
    "kamerton_triton/kernels/residual/residual.py": 2,
    "kamerton_triton/kernels/rms_norm/rms_norm.py": 5,
    "kamerton_triton/kernels/softmax_cross_entropy/softmax_cross_entropy.py": 5,
}


def _launches(source: str) -> tuple[list[int], list[str]]:
    """Return every JIT launch line and every launch that lacks the exact shared policy."""

    lines: list[int] = []
    violations: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Subscript)):
            continue
        target = node.func.value
        name = target.attr if isinstance(target, ast.Attribute) else getattr(target, "id", "")
        if not name.endswith("_kernel"):
            continue
        lines.append(node.lineno)
        values = [
            ast.unparse(item.value) for item in node.keywords if item.arg == "enable_fp_fusion"
        ]
        if values != [_POLICY_NAME]:
            violations.append(f"line {node.lineno}: enable_fp_fusion={values}")
    return lines, violations


def _escape_hatches(source: str) -> list[str]:
    """Name every code use of the fusion knob or a compile/launch path the scanner cannot see."""

    tree = ast.parse(source)
    docstrings = {
        id(node.body[0].value)
        for node in ast.walk(tree)
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef))
        and node.body
        and isinstance(node.body[0], ast.Expr)
        and isinstance(node.body[0].value, ast.Constant)
    }
    found: list[str] = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Constant)
            and id(node) not in docstrings
            and isinstance(node.value, str)
            and "TRITON_DEFAULT_FP_FUSION" in node.value
        ):
            found.append(node.value)
        if isinstance(node, ast.Attribute) and node.attr in ("default_fp_fusion", "warmup"):
            found.append(node.attr)
        if (
            isinstance(node, ast.Attribute)
            and node.attr == "compile"
            and isinstance(node.value, ast.Name)
            and node.value.id == "triton"
        ):
            found.append("triton.compile")
    return found


def _production_sources() -> dict[str, str]:
    return {
        path.relative_to(_PACKAGE).as_posix(): path.read_text(encoding="utf-8")
        for path in sorted(_PACKAGE.rglob("*.py"))
    }


class WhenTheStrictCompilePolicyIsRead:
    def should_forbid_contraction_through_a_false_fusion_option(self) -> None:
        # Given: the compile-policy module every python_triton launch imports
        module = compile_policy

        # When: its one launch option and the route label the probes attest are read
        policy, fusion = STRICT_CONTRACTION_POLICY, module.STRICT_ENABLE_FP_FUSION

        # Then: forbidden contraction is carried by an exact False compile option
        assert policy == "forbid"
        assert fusion is False


class WhenEveryProductionSourceIsScanned:
    def should_find_the_exact_launch_inventory_each_passing_the_shared_policy(self) -> None:
        # Given: every production source of the python_triton package
        sources = _production_sources()

        # When: every JIT launch is located and checked
        scanned = {path: _launches(source) for path, source in sources.items()}

        # Then: the inventory is exact in both directions and no launch lacks the policy
        found = {path: len(lines) for path, (lines, _) in scanned.items() if lines}
        assert found == _LAUNCHES
        assert [item for _, (_, violations) in scanned.items() for item in violations] == []

    def should_never_consult_the_environment_knob_or_another_launch_path(self) -> None:
        # Given: every production source of the python_triton package
        sources = _production_sources()

        # When: code (not documentation) naming the knob or another compile path is searched
        found = {path: _escape_hatches(source) for path, source in sources.items()}

        # Then: the contraction route cannot come from the environment or an unscanned path
        assert {path: names for path, names in found.items() if names} == {}


class WhenTheScannerMeetsAControlSource:
    @pytest.mark.parametrize(
        ("source", "expected"),
        [
            pytest.param("module.a_kernel[(1,)](flag)\n", 1, id="missing_keyword"),
            pytest.param(
                "module.a_kernel[(1,)](flag, enable_fp_fusion=True)\n", 1, id="fusion_enabled"
            ),
            pytest.param(
                "module.a_kernel[(1,)](flag, enable_fp_fusion=False)\n", 1, id="literal_not_policy"
            ),
            pytest.param(
                "module.a_kernel[(1,)](flag, enable_fp_fusion=STRICT_ENABLE_FP_FUSION)\n",
                0,
                id="shared_policy",
            ),
            pytest.param("table[verb](payload)\n", 0, id="not_a_kernel_launch"),
        ],
    )
    def should_report_exactly_the_launches_that_lack_the_shared_policy(
        self, source: str, expected: int
    ) -> None:
        # Given: one control source

        # When: the scanner reads it
        _lines, violations = _launches(source)

        # Then: only a missing, literal or permissive keyword is a violation
        assert len(violations) == expected


def _compiled(**overrides: object) -> SimpleNamespace:
    metadata = {
        "hash": "c" * 64,
        "backend_name": "hip",
        "triton_version": "3.8.0",
        "warp_size": 32,
        "shared": 0,
        "matrix_instr_nonkdim": 0,
        "enable_fp_fusion": False,
    }
    metadata.update(overrides)
    return SimpleNamespace(metadata=SimpleNamespace(**metadata))


class WhenAnExecutedProbeReportsItsCompiledContractionRoute:
    def should_publish_the_forbidden_policy_read_back_from_compiled_metadata(self) -> None:
        # Given: compiled metadata whose resolved fusion option is False

        # When: the executed probe observation is formed
        probe = _executed_probe(_compiled())

        # Then: the evidence document attests the forbidden contraction route
        assert probe.evidence_document()["contraction_policy"] == "forbid"

    @pytest.mark.parametrize(
        "fusion",
        [
            pytest.param(True, id="fusion_enabled"),
            pytest.param(None, id="fusion_not_reported"),
        ],
    )
    def should_refuse_to_attest_a_route_the_compiler_did_not_confirm(self, fusion: object) -> None:
        # Given: compiled metadata that enables or omits the fusion option
        compiled = _compiled(enable_fp_fusion=fusion)

        # When: an executed probe is formed from it
        with pytest.raises(CapabilitySnapshotError) as refused:
            _executed_probe(compiled)

        # Then: no executed observation can claim the forbidden policy
        assert "forbidden contraction policy" in str(refused.value)


class WhenTheEscapeHatchScannerMeetsAControlSource:
    @pytest.mark.parametrize(
        ("source", "expected"),
        [
            pytest.param(
                'os.environ["TRITON_DEFAULT_FP_FUSION"] = "1"\n',
                ["TRITON_DEFAULT_FP_FUSION"],
                id="environment_knob",
            ),
            pytest.param(
                "knobs.language.default_fp_fusion = True\n",
                ["default_fp_fusion"],
                id="knob_attribute",
            ),
            pytest.param("triton.compile(source)\n", ["triton.compile"], id="direct_compile"),
            pytest.param("kernel.warmup(grid=(1,))\n", ["warmup"], id="warmup_launch"),
            pytest.param('"""Mentions TRITON_DEFAULT_FP_FUSION."""\n', [], id="docstring_only"),
        ],
    )
    def should_name_every_code_escape_hatch_and_ignore_documentation(
        self, source: str, expected: list[str]
    ) -> None:
        # Given: one control source

        # When: the escape-hatch scanner reads it
        found = _escape_hatches(source)

        # Then: code paths are named and documentation is not
        assert found == expected
