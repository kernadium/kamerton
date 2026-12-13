"""Functor-closure controls for launches through the cpp_hip generic HIP program kernels."""

from dataclasses import replace
from pathlib import Path

import pytest
from kamerton_quality.manual_core._manual_core_scopes import load_scope_registry
from kamerton_quality.manual_core.manual_core import check_manual_core
from kamerton_quality.manual_core.manual_core_optimizer_device_cpp import (
    optimizer_device_cpp_findings,
)

from tools.quality.tests.manual_core.manual_core_optimizer_device_test_support import (
    _fixture,
    _write_source,
)

_REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
_PROGRAM = Path("src/cpp/hip/source/optimizer/device_program/adamw32_program.hpp")
_ADAPTER = Path("src/cpp/hip/source/backend/optimizer_device_program_launch.hip")
_NAMESPACE = "kamerton::hip::optimizer::device_program::"
_BINDINGS = (
    f"{_PROGRAM.as_posix()}#{_NAMESPACE}UpdateParameter",
    f"{_PROGRAM.as_posix()}#{_NAMESPACE}run_element_program",
)
_PROGRAM_SOURCE = (
    "#include <hip/hip_runtime.h>\n"
    "#include <cstdint>\n"
    "namespace kamerton::hip::optimizer::device_program {\n"
    "constexpr std::uint64_t block_elements = 64U;\n"
    "struct UpdateParameter final {\n"
    "  float* parameter;\n"
    "  __device__ void operator()(std::uint64_t element) const { parameter[element] = 0.0F; }\n"
    "};\n"
    "struct UnregisteredUpdate final {\n"
    "  float* parameter;\n"
    "  __device__ void operator()(std::uint64_t element) const { parameter[element] = 1.0F; }\n"
    "};\n"
    "template <typename ElementProgram>\n"
    "__global__ void run_element_program(ElementProgram program, std::uint64_t count) {\n"
    "  const std::uint64_t element = (blockIdx.x * blockDim.x) + threadIdx.x;\n"
    "  if (element < count) { program(element); }\n"
    "}\n"
    "}  // namespace kamerton::hip::optimizer::device_program\n"
)
_ADAPTER_SOURCE = (
    "#include <hip/hip_runtime.h>\n"
    '#include "../optimizer/device_program/adamw32_program.hpp"\n'
    "namespace device_program = ::kamerton::hip::optimizer::device_program;\n"
    "void launch(float* parameter, std::uint64_t count, hipStream_t stream) {\n"
    "  const bool wide = device_program::block_elements < count && count > 0U;\n"
    "  device_program::run_element_program<\n"
    "      device_program::UpdateParameter>\n"
    "      <<<1, 64, 0U, stream>>>(device_program::UpdateParameter{parameter}, count);\n"
    "  ::kamerton::hip::optimizer::device_program::run_element_program<\n"
    "      ::kamerton::hip::optimizer::device_program::UpdateParameter><<<1, 64>>>(\n"
    "      device_program::UpdateParameter{parameter}, count);\n"
    "  (void)wide;\n"
    "}\n"
)


def _bound_findings(root: Path) -> tuple[tuple[str, str], ...]:
    roles = load_scope_registry(root).optimizer_device_roles
    role = next(item for item in roles if item.engine_id == "cpp_hip")
    paths = (root / _PROGRAM, root / _ADAPTER)
    bound = replace(role, static_program_bindings=_BINDINGS)
    return tuple(
        (finding.rule_id, finding.subject)
        for finding in optimizer_device_cpp_findings(root, paths, (bound,))
    )


def test_should_pass_when_generic_kernel_launches_only_registered_program_units(
    tmp_path: Path,
) -> None:
    # Given: wrapped and fully qualified launches of a registered functor, a comparison with a
    # program constant, and an unregistered functor that no adapter launches
    root = _fixture((tmp_path / "repo").resolve())
    _write_source(root, _PROGRAM, _PROGRAM_SOURCE)
    _write_source(root, _ADAPTER, _ADAPTER_SOURCE)
    # When: the C++ scan applies the synthetic cpp_hip bindings
    observed = _bound_findings(root)
    # Then: registered units launched through the generic kernel pass
    assert observed == ()


@pytest.mark.parametrize(
    "appended",
    (
        pytest.param(
            "void bypass(float* value) {\n"
            "  device_program::run_element_program<device_program::UnregisteredUpdate>\n"
            "      <<<1, 64>>>(device_program::UnregisteredUpdate{value}, 1U);\n}\n",
            id="unregistered-program-functor",
        ),
        pytest.param(
            "struct AdapterUpdate final {\n"
            "  __device__ void operator()(std::uint64_t element) const { (void)element; }\n};\n"
            "void bypass() {\n"
            "  device_program::run_element_program<AdapterUpdate>\n"
            "      <<<1, 64>>>(AdapterUpdate{}, 1U);\n}\n",
            id="adapter-local-functor",
        ),
        pytest.param(
            "void bypass() {\n"
            "  auto update = [] __device__ (std::uint64_t element) { (void)element; };\n"
            "  device_program::run_element_program<decltype(update)><<<1, 64>>>(update, 1U);\n}\n",
            id="lambda-functor",
        ),
        pytest.param(
            "void bypass(float* value) {\n"
            "  device_program::run_element_program<<<1, 64>>>(\n"
            "      device_program::UnregisteredUpdate{value}, 1U);\n}\n",
            id="deduced-launch",
        ),
        pytest.param(
            "using device_program::run_element_program;\n"
            "void bypass(float* value) {\n"
            "  run_element_program<device_program::UpdateParameter><<<1, 64>>>(\n"
            "      device_program::UpdateParameter{value}, 1U);\n}\n",
            id="imported-launch",
        ),
        pytest.param(
            "namespace program = ::kamerton::hip::optimizer::device_program;\n"
            "void bypass(float* value) {\n"
            "  program::run_element_program<program::UpdateParameter><<<1, 64>>>(\n"
            "      program::UpdateParameter{value}, 1U);\n}\n",
            id="aliased-launch",
        ),
    ),
)
def test_should_reject_generic_kernel_launch_when_program_unit_is_not_registered(
    tmp_path: Path, appended: str
) -> None:
    # Given: the lawful fixture plus one launch that hides or borrows an unregistered unit
    root = _fixture((tmp_path / "repo").resolve())
    _write_source(root, _PROGRAM, _PROGRAM_SOURCE)
    _write_source(root, _ADAPTER, _ADAPTER_SOURCE + appended)
    # When: the C++ scan applies the synthetic cpp_hip bindings
    observed = _bound_findings(root)
    # Then: the functor-closure scope rule fires only on the appended adapter lines
    first_appended_line = _ADAPTER_SOURCE.count("\n") + 1
    assert observed
    assert {rule_id for rule_id, _ in observed} == {"MCORE_OPTIMIZER_DEVICE_SCOPE"}
    assert all(subject.startswith(f"{_ADAPTER.as_posix()}:") for _, subject in observed)
    assert min(int(subject.rsplit(":", 1)[1]) for _, subject in observed) >= first_appended_line


def test_should_reject_unregistered_launch_when_cpp_hip_registry_row_is_not_activated(
    tmp_path: Path,
) -> None:
    # Given: the authenticated registry, whose cpp_hip row records no program binding yet
    root = _fixture((tmp_path / "repo").resolve())
    _write_source(
        root,
        _ADAPTER,
        "void launch(float* value) {\n"
        "  device_program::run_element_program<device_program::UnregisteredUpdate>\n"
        "      <<<1, 64>>>(device_program::UnregisteredUpdate{value}, 1U);\n}\n",
    )
    # When: the full manual-core gate scans the adapter alone
    result = check_manual_core(root)
    # Then: the launch argument is refused without any registered kernel being present
    assert tuple(finding.rule_id for finding in result.findings) == (
        "MCORE_OPTIMIZER_DEVICE_SCOPE",
    )
    assert result.findings[0].subject == f"{_ADAPTER.as_posix()}:2"
