"""Focused controls for ARCH-001 C++ optimizer-device source roles."""

from pathlib import Path

import pytest
from kamerton_quality.manual_core._manual_core_scopes import load_scope_registry
from kamerton_quality.manual_core.manual_core import check_manual_core
from kamerton_quality.manual_core.manual_core_optimizer_device_cpp import (
    _without_comments_and_literals,
)

from tools.quality.tests.manual_core.manual_core_optimizer_device_test_support import (
    _fixture,
    _write_source,
    assert_optimizer_device_role_roots,
)

_REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
_SCOPE_PATH = Path("spec/manual-core-scopes.json")
_EXCEPTION_PATH = Path("spec/manual-core-exceptions.json")
_HOST_ROOT = Path("src/cpp/kokkos/source/optimizer")
_DEVICE_ROOT = _HOST_ROOT / "device_program"
_ADAPTER_ROOT = Path("src/cpp/kokkos/source/backend")


@pytest.mark.parametrize(
    "number",
    ("1'000", "0b1010'0101U", "0x7fff'ffffU", "1'2.3'4e+5'6"),
    ids=["decimal", "binary", "hexadecimal", "floating"],
)
def test_should_retain_numeric_tokens_when_masking_cpp_non_code(number: str) -> None:
    # Given: a numeric separator before code and a comment containing an apostrophe
    source = f"auto value = {number}; hipMalloc(p, 4); // HIP's comment\n"
    # When: comments and literals are masked
    masked = _without_comments_and_literals(source)
    # Then: numeric text and actual code survive, with offsets and newlines preserved
    assert masked.startswith(f"auto value = {number}; hipMalloc(p, 4); ")
    assert "HIP" not in masked
    assert len(masked) == len(source)
    assert masked.count("\n") == source.count("\n")


@pytest.mark.parametrize(
    "literal",
    (
        "'x'",
        r"'\''",
        r"'\\'",
        "L'x'",
        "u'x'",
        "U'x'",
        "u8'x'",
        '"hipMalloc"',
        r'"escaped \" hipMalloc"',
        'L"hipMalloc"',
        'u8"hipMalloc"',
        "/* hipMalloc; 1'000 */",
        "// hipMalloc; 1'000\n",
    ),
    ids=[
        "character",
        "escaped-quote",
        "escaped-slash",
        "wide-character",
        "utf16-character",
        "utf32-character",
        "utf8-character",
        "string",
        "escaped-string",
        "wide-string",
        "utf8-string",
        "block-comment",
        "line-comment",
    ],
)
def test_should_mask_non_code_when_numeric_separators_neighbor_real_literals(literal: str) -> None:
    # Given: real literals/comments between numeric tokens and actual code
    source = f"1'000; {literal}; 0x7fff'ffffU; hipFree(p);"
    # When: the same lexical masker inspects the complete source
    masked = _without_comments_and_literals(source)
    # Then: literal contents disappear, but following code and token boundaries survive
    assert "hipMalloc" not in masked
    assert masked.startswith("1'000; ")
    assert masked.endswith("; 0x7fff'ffffU; hipFree(p);")
    assert masked.removeprefix("1'000; ").split(";", 1)[0].strip() in {"", "L", "u", "U", "u8"}
    assert len(masked) == len(source)
    assert masked.count("\n") == source.count("\n")


def _rule_ids(root: Path) -> tuple[str, ...]:
    return tuple(finding.rule_id for finding in check_manual_core(root).findings)


def test_should_authenticate_exact_cpp_kokkos_cpp_roles_when_scope_registry_is_loaded() -> None:
    # Given: the checked-in exact v5 scope registry.
    # When: the existing reader authenticates its roles and bindings.
    registry = load_scope_registry(_REPOSITORY_ROOT)
    roles = registry.optimizer_device_roles
    role = next(item for item in roles if item.engine_id == "cpp_kokkos")
    # Then: cpp_kokkos alone owns these exact C++ source roles and closed programs.
    assert (role.engine_id, role.projection_id) == ("cpp_kokkos", "cpp")
    assert_optimizer_device_role_roots(
        role,
        host_root=_HOST_ROOT,
        device_root=_DEVICE_ROOT,
        adapter_root=_ADAPTER_ROOT,
    )
    assert role.device_permitted_compiler_namespaces == (
        "Kokkos_Core.hpp",
        "Kokkos_MathematicalFunctions.hpp",
    )
    assert tuple(binding.rsplit("::", 1)[-1] for binding in role.static_program_bindings) == (
        "ValidateFinite",
        "AdvanceCohortProducts",
        "UpdateParameter",
        "MaterializeQ8Codebook",
        "UpdateHybridQ8Block",
        "CopyParameter",
        "CopyFp32Moments",
        "CopyQ8Moments",
        "CopyCohortProducts",
        "ResetFp32Slice",
        "ResetParameterSlice",
        "ReencodeResetQ8Blocks",
        "ResetCohortProducts",
    )


def test_should_pass_when_static_program_and_adapter_bindings_are_exact(tmp_path: Path) -> None:
    # Given: closed compiler functors and an adapter that selects each by name.
    root = _fixture((tmp_path / "repo").resolve())
    _write_source(
        root,
        _DEVICE_ROOT / "adamw32_state.hpp",
        "#include <Kokkos_Core.hpp>\n"
        "namespace kamerton::kokkos::optimizer::device_program {\n"
        "template <typename T> struct ValidateFinite final {};\n}\n",
    )
    _write_source(
        root,
        _DEVICE_ROOT / "adamw32_step.hpp",
        "#include <Kokkos_Core.hpp>\n"
        "#include <Kokkos_MathematicalFunctions.hpp>\n"
        "namespace kamerton::kokkos::optimizer::device_program {\n"
        "template <typename T> struct AdvanceCohortProducts final {};\n"
        "template <typename T> struct UpdateParameter final {};\n}\n",
    )
    _write_source(
        root,
        _DEVICE_ROOT / "hybrid_q8.hpp",
        "#include <Kokkos_Core.hpp>\n"
        "namespace kamerton::kokkos::optimizer::device_program {\n"
        "template <typename T> struct MaterializeQ8Codebook final {};\n"
        "template <typename T> struct UpdateHybridQ8Block final {};\n}\n",
    )
    _write_source(
        root,
        _DEVICE_ROOT / "reset_state.hpp",
        "#include <Kokkos_Core.hpp>\n"
        "namespace kamerton::kokkos::optimizer::device_program {\n"
        "template <typename T> struct CopyParameter final {};\n"
        "template <typename T> struct CopyFp32Moments final {};\n"
        "template <typename T> struct CopyQ8Moments final {};\n"
        "template <typename T> struct CopyCohortProducts final {};\n"
        "template <typename T> struct ResetFp32Slice final {};\n"
        "template <typename T> struct ResetParameterSlice final {};\n"
        "template <typename T> struct ReencodeResetQ8Blocks final {};\n"
        "template <typename T> struct ResetCohortProducts final {};\n}\n",
    )
    _write_source(
        root,
        _ADAPTER_ROOT / "optimizer.cpp",
        "void bind() {\n"
        "  device_program::ValidateFinite<int> finite;\n"
        "  device_program::AdvanceCohortProducts<int> ages;\n"
        "  device_program::UpdateParameter<int> update;\n"
        "  device_program::MaterializeQ8Codebook<int> q8_codebook;\n"
        "  device_program::UpdateHybridQ8Block<int> q8_update;\n"
        "  device_program::CopyParameter<int> copy_parameter;\n"
        "  device_program::CopyFp32Moments<int> copy_fp32_moments;\n"
        "  device_program::CopyQ8Moments<int> copy_q8_moments;\n"
        "  device_program::CopyCohortProducts<int> copy_products;\n"
        "  device_program::ResetFp32Slice<int> reset_fp32;\n"
        "  device_program::ResetParameterSlice<int> reset_parameter;\n"
        "  device_program::ReencodeResetQ8Blocks<int> reencode_q8;\n"
        "  device_program::ResetCohortProducts<int> reset_products;\n"
        "}\n",
    )
    # When: the existing manual_core gate scans the exact role split.
    result = check_manual_core(root)
    # Then: the static program and adapter bindings are accepted.
    assert result.status == "passed"
    assert result.findings == ()


@pytest.mark.parametrize(
    ("logical_path", "source", "expected_rule"),
    (
        pytest.param(
            Path("src/cpp/other/source/optimizer/device_program/update.hpp"),
            "#include <Kokkos_Core.hpp>\nstruct Update final {};\n",
            "MCORE_OPTIMIZER_DEVICE_SCOPE",
            id="unregistered-program",
        ),
        pytest.param(
            _HOST_ROOT / "state.cpp",
            "#include <Kokkos_Core.hpp>\n",
            "MCORE_OPTIMIZER_DEVICE_HOST_IMPORT",
            id="host-runtime-import",
        ),
        pytest.param(
            _HOST_ROOT / "state.cpp",
            "namespace Runtime = Kokkos;\n",
            "MCORE_OPTIMIZER_DEVICE_HOST_IMPORT",
            id="host-runtime-alias",
        ),
        pytest.param(
            _DEVICE_ROOT / "adamw32_state.hpp",
            "#include <Kokkos_Core.hpp>\n"
            "namespace kamerton::kokkos::optimizer::device_program {\n"
            "template <typename T> struct ValidateFinite final {};\n"
            "Kokkos::Experimental::AdamW vendor_optimizer;\n}\n",
            "MCORE_OPTIMIZER_DEVICE_POLICY_LEAK",
            id="vendor-policy",
        ),
        pytest.param(
            _DEVICE_ROOT / "adamw32_state.hpp",
            "#include <Kokkos_Core.hpp>\n"
            '#include "../../backend/optimizer.hpp"\n'
            "namespace kamerton::kokkos::optimizer::device_program {\n"
            "template <typename T> struct ValidateFinite final {};\n}\n",
            "MCORE_OPTIMIZER_DEVICE_PROGRAM_CYCLE",
            id="program-adapter-cycle",
        ),
        pytest.param(
            _DEVICE_ROOT / "adamw32_state.hpp",
            "#include <Kokkos_Core.hpp>\n"
            "namespace kamerton::kokkos::optimizer::device_program {\n"
            "template <typename T> struct ValidateFinite final {};\n"
            "void launch() { Kokkos::parallel_for(1, [] {}); }\n}\n",
            "MCORE_OPTIMIZER_DEVICE_SCOPE",
            id="program-runtime-launch",
        ),
        pytest.param(
            _DEVICE_ROOT / "adamw32_state.hpp",
            "#include <Kokkos_Core.hpp>\n"
            "namespace Runtime = Kokkos;\n"
            "namespace kamerton::kokkos::optimizer::device_program {\n"
            "template <typename T> struct ValidateFinite final {};\n}\n",
            "MCORE_OPTIMIZER_DEVICE_SCOPE",
            id="program-runtime-alias",
        ),
    ),
)
def test_should_report_exact_cpp_optimizer_rule_when_role_boundary_is_violated(
    tmp_path: Path, logical_path: Path, source: str, expected_rule: str
) -> None:
    # Given: one isolated C++ optimizer role violation.
    root = _fixture((tmp_path / "repo").resolve())
    _write_source(root, logical_path, source)
    # When: the existing manual-core gate scans that source.
    # Then: exactly the expected role-boundary rule fires.
    assert _rule_ids(root) == (expected_rule,)


def test_should_accept_the_cpp_kokkos_role_split_when_checked_in_source_is_scanned() -> None:
    # Given: the full checked-in source as the positive source-boundary control.
    # When: the existing manual-core gate scans the repository.
    result = check_manual_core(_REPOSITORY_ROOT)
    # Then: the cpp_kokkos role split is accepted without findings.
    assert result.status == "passed"
    assert result.findings == ()


def test_should_reject_host_runtime_import_when_an_adjacent_cpp_suffix_is_scanned(
    tmp_path: Path, adjacent_cpp_suffix: str
) -> None:
    # Given: a policy-complete host role with a runtime import in an adjacent suffix.
    root = _fixture((tmp_path / "repo").resolve())
    _write_source(
        root, _HOST_ROOT / f"adjacent{adjacent_cpp_suffix}", "#include <Kokkos_Core.hpp>\n"
    )
    # When: the actual manual-core enumeration and optimizer-device boundary inspect it.
    findings = _rule_ids(root)
    # Then: the same host-import rule fires instead of silently omitting the source.
    assert findings == ("MCORE_OPTIMIZER_DEVICE_HOST_IMPORT",)
