"""Given/When/Then contract: Triton kernels call no Triton jit helper with an annotated default.

The pinned Triton compiles a called @jit function's annotated parameter default through an
ast.AnnAssign built without ``simple`` (triton/compiler/code_generator.py:643), which CPython 3.14
reports as a DeprecationWarning; under the gate's -W error that is a compile failure, and a warm
Triton cache hides it. Triton therefore reduces sums with tl.reduce and its own combine. This
static contract parses every production source and rejects a call to any standard-library jit
function of the pinned wheel that has an annotated default; the scanner is proven on controls.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Final

import pytest

_PACKAGE: Final = Path(__file__).resolve().parents[2] / "src"
# Triton 3.9.0+git0a6e13e6.rocm10.2.0 language @jit functions with a parameter that has
# both an annotation and a default (3.9.0 fixed ast.AnnAssign simple=1 at
# triton/compiler/code_generator.py:668; this static list stays as a guard against
# standard-library reduction helpers and is not compilation or device evidence).
_ANNOTATED_DEFAULT_HELPERS: Final = frozenset(
    {
        "bitonic_merge",
        "cumprod",
        "cumsum",
        "philox",
        "philox_impl",
        "rand",
        "rand4x",
        "randint",
        "randint4x",
        "randn",
        "randn4x",
        "sort",
        "sum",
        "topk",
    }
)


def _annotated_default_calls(source: str) -> list[str]:
    """Return every `tl.<helper>(...)` call whose helper compiles an annotated default."""

    return [
        f"{node.lineno}:tl.{node.func.attr}"
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "tl"
        and node.func.attr in _ANNOTATED_DEFAULT_HELPERS
    ]


class WhenProductionKernelsAreScannedForAnnotatedDefaultHelpers:
    def should_find_no_call_in_any_production_source(self) -> None:
        # Given: every production source of the python_triton package
        sources = sorted(_PACKAGE.rglob("*.py"))

        # When: each is scanned for calls to an annotated-default standard-library helper
        found = {
            str(path.relative_to(_PACKAGE)): calls
            for path in sources
            if (calls := _annotated_default_calls(path.read_text(encoding="utf-8")))
        }

        # Then: none remains, and the scan covered the Triton kernel modules
        assert found == {}
        assert any(path.name == "_rms_norm_triton.py" for path in sources)

    @pytest.mark.parametrize(
        ("source", "expected"),
        (
            pytest.param("total = tl.sum(values, axis=0)\n", ["1:tl.sum"], id="sum"),
            pytest.param("scan = tl.cumsum(values, 0)\n", ["1:tl.cumsum"], id="cumsum"),
            pytest.param("noise = tl.rand(seed, offsets)\n", ["1:tl.rand"], id="rand"),
            pytest.param("total = tl.reduce(values, 0, _add_pair)\n", [], id="owned-reduce"),
            pytest.param("peak = tl.max(values, axis=0)\n", [], id="max-has-no-annotation"),
        ),
    )
    def should_report_exactly_the_annotated_default_helper_calls(
        self, source: str, expected: list[str]
    ) -> None:
        # Given: one control source line
        # When: the scanner reads it
        calls = _annotated_default_calls(source)

        # Then: it names exactly the helper calls that compile an annotated default
        assert calls == expected
