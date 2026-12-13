"""Focused controls for the ARCH-001 native HIP (cpp_hip) optimizer-device source rules."""

from dataclasses import replace
from pathlib import Path

import pytest
from kamerton_quality.manual_core._manual_core_scopes import (
    OptimizerDeviceRole,
    load_scope_registry,
)
from kamerton_quality.manual_core.manual_core import check_manual_core
from kamerton_quality.manual_core.manual_core_optimizer_device_cpp import (
    optimizer_device_cpp_findings,
)

from tools.quality.tests.manual_core.manual_core_optimizer_device_test_support import (
    _fixture,
    _write_source,
)

_REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
_HIP_SOURCE = Path("src/cpp/hip/source")
_HOST_ROOT = _HIP_SOURCE / "optimizer"
_PROGRAM_ROOT = _HOST_ROOT / "device_program"
_ADAPTER_ROOT = _HIP_SOURCE / "backend"
_PROGRAM = _PROGRAM_ROOT / "adamw32_step.hip"
_ADAPTER = _ADAPTER_ROOT / "optimizer_device_adapter.cpp"
_BINDING = f"{_PROGRAM.as_posix()}#kamerton::hip::optimizer::device_program::UpdateParameter"
_HEADER = "#include <hip/hip_runtime.h>\n"
_KERNEL = (
    "namespace kamerton::hip::optimizer::device_program {\n"
    "__device__ float decayed(float value) { return value * 0.5F; }\n"
    "__global__ __launch_bounds__(64) void UpdateParameter(float* parameter) {\n"
    "  const unsigned element = blockIdx.x * blockDim.x + threadIdx.x + hipThreadIdx_x * 0U;\n"
    "  __syncthreads();\n"
    "  parameter[element] = decayed(parameter[element]);\n"
    "}\n"
    "}  // namespace kamerton::hip::optimizer::device_program\n"
)
_ADAPTER_SOURCE = (
    "#include <hip/hip_runtime.h>\n"
    "#include <rocblas/rocblas.h>\n"
    "namespace kamerton::hip::backend {\n"
    "rocblas_handle rocblas();\n"
    "void launch(float* parameter, hipStream_t stream) {\n"
    "  optimizer::device_program::UpdateParameter<<<1, 64, 0, stream>>>(parameter);\n"
    "  (void)hipStreamSynchronize(stream);\n"
    "}\n"
    "}  // namespace kamerton::hip::backend\n"
)


def _rule_ids(root: Path) -> tuple[str, ...]:
    return tuple(finding.rule_id for finding in check_manual_core(root).findings)


def _cpp_hip_role(root: Path) -> OptimizerDeviceRole:
    roles = load_scope_registry(root).optimizer_device_roles
    return next(role for role in roles if role.engine_id == "cpp_hip")


def _bound_scan(
    root: Path, *logical_paths: Path, bindings: tuple[str, ...] = (_BINDING,)
) -> tuple[str, ...]:
    role = replace(_cpp_hip_role(root), static_program_bindings=bindings)
    paths = tuple(root / logical_path for logical_path in logical_paths)
    return tuple(finding.rule_id for finding in optimizer_device_cpp_findings(root, paths, (role,)))


def test_should_pass_bound_hip_program_when_only_device_primitives_are_used(
    tmp_path: Path,
) -> None:
    # Given: a bound kernel using the permitted header, and a launching rocBLAS adapter
    root = _fixture((tmp_path / "repo").resolve())
    _write_source(root, _PROGRAM, _HEADER + _KERNEL)
    _write_source(root, _ADAPTER, _ADAPTER_SOURCE)
    _write_source(root, _HOST_ROOT / "state.cpp", "namespace kamerton :: hip :: optimizer {}\n")
    # When: the C++ scan applies the synthetic cpp_hip binding
    observed = _bound_scan(root, _PROGRAM, _ADAPTER, _HOST_ROOT / "state.cpp")
    # Then: the ARCH-001 allowance admits the program without any finding
    assert observed == ()


@pytest.mark.parametrize("runtime", (False, True), ids=("declaration", "runtime-negative"))
def test_should_scan_wrapped_kernel_when_numeric_separator_precedes_apostrophe_comment(
    tmp_path: Path, runtime: bool
) -> None:
    # Given: the real declaration shape, a hex separator, and a later comment apostrophe
    root = _fixture((tmp_path / "repo").resolve())
    source = (
        _HEADER
        + "constexpr unsigned magnitude_mask = 0x7fff'ffffU;\n"
        + ("void allocate(void** p) { hipMalloc(p, 4); }\n" if runtime else "")
        + "template <typename BlockProgram>\n"
        + "__global__ void __launch_bounds__(q8_block_elements)\n"
        + "    run_block_program(BlockProgram program) {\n"
        + "  // Preserve HIP's public device builtin spelling.\n"
        + "  program(blockIdx.x, threadIdx.x);\n}\n"
    )
    _write_source(root, _PROGRAM, source)
    binding = f"{_PROGRAM.as_posix()}#kamerton::hip::optimizer::device_program::run_block_program"
    # When: the bound HIP program is inspected through the existing source scanner
    observed = _bound_scan(root, _PROGRAM, bindings=(binding,))
    # Then: the declaration survives masking, but an actual runtime call remains forbidden
    assert observed == (("MCORE_OPTIMIZER_DEVICE_PROGRAM_CYCLE",) if runtime else ())


def test_should_keep_runtime_header_lawful_when_unbound_program_calls_no_runtime(
    tmp_path: Path,
) -> None:
    # Given: an cpp_hip program whose only HIP dependency is the permitted runtime header
    root = _fixture((tmp_path / "repo").resolve())
    _write_source(root, _PROGRAM, _HEADER + _KERNEL)
    # When: the full gate checks it against the real registry, which records no binding yet
    observed = _rule_ids(root)
    # Then: only the missing activation binding fires; the header itself is no cycle
    assert observed == ("MCORE_OPTIMIZER_DEVICE_SCOPE",)


def test_should_fire_program_cycle_when_permitted_header_program_calls_runtime(
    tmp_path: Path,
) -> None:
    # Given: the same unbound program plus one adapter-owned runtime allocation
    root = _fixture((tmp_path / "repo").resolve())
    runtime_call = "void allocate(void** buffer) { (void)hipMalloc(buffer, sizeof(float)); }\n"
    _write_source(root, _PROGRAM, _HEADER + _KERNEL + runtime_call)
    # When: the full gate checks it
    observed = _rule_ids(root)
    # Then: the narrow allowance is withdrawn by exactly the program-cycle rule
    assert observed == ("MCORE_OPTIMIZER_DEVICE_PROGRAM_CYCLE",)


@pytest.mark.parametrize(
    ("appended", "expected_suffix"),
    (
        pytest.param("#include <hip/hip_runtime_api.h>\n", "PROGRAM_CYCLE", id="hip-runtime-api"),
        pytest.param('#include "hip/hip_bf16.h"\n', "PROGRAM_CYCLE", id="hip-bf16-header"),
        pytest.param(
            '#include "../../backend/hip_device_executor.hpp"\n',
            "PROGRAM_CYCLE",
            id="backend-include",
        ),
        pytest.param(
            "void copy(void* to) { (void)hipMemcpy(to, to, 4, hipMemcpyDefault); }\n",
            "PROGRAM_CYCLE",
            id="memcpy",
        ),
        pytest.param(
            "void wait(hipStream_t stream) { (void)hipStreamSynchronize(stream); }\n",
            "PROGRAM_CYCLE",
            id="stream",
        ),
        pytest.param(
            "void mark(hipEvent_t event) { (void)hipEventRecord(event, nullptr); }\n",
            "PROGRAM_CYCLE",
            id="event",
        ),
        pytest.param(
            "void run() { hipLaunchKernelGGL(UpdateParameter, 1, 1, 0, 0, nullptr); }\n",
            "PROGRAM_CYCLE",
            id="launch-wrapper",
        ),
        pytest.param(
            "void run(float* value) { UpdateParameter<<<1, 1>>>(value); }\n",
            "PROGRAM_CYCLE",
            id="chevron-launch",
        ),
        pytest.param("#define ALLOCATE hipMalloc\n", "PROGRAM_CYCLE", id="macro-alias"),
        pytest.param("auto* const allocate = &hipMalloc;\n", "PROGRAM_CYCLE", id="pointer-alias"),
        pytest.param(
            "void start() { (void)hip_init(); }\n", "PROGRAM_CYCLE", id="unprefixed-runtime"
        ),
        pytest.param(
            "void run() { (void)__hipPushCallConfiguration(1, 1); }\n",
            "PROGRAM_CYCLE",
            id="launch-configuration",
        ),
        pytest.param(
            "auto const extent = make_hipExtent(1, 1, 1);\n", "PROGRAM_CYCLE", id="copy-extent"
        ),
        pytest.param(
            "unsigned lane() { return hipThreadIdx_w; }\n",
            "PROGRAM_CYCLE",
            id="unknown-coordinate",
        ),
        pytest.param("std::function<void()> selected;\n", "PROGRAM_CYCLE", id="dynamic-program"),
        pytest.param("#define JOIN(left, right) left##right\n", "SCOPE", id="token-pasting"),
        pytest.param("#include <Kokkos_Core.hpp>\n", "SCOPE", id="kokkos-header"),
        pytest.param(
            "__global__ void Other(float* value) { value[0] = 0.0F; }\n",
            "SCOPE",
            id="unregistered-kernel",
        ),
        pytest.param("#include <rocblas/rocblas.h>\n", "POLICY_LEAK", id="vendor-blas"),
        pytest.param("using VendorOptimizer = AdamW;\n", "POLICY_LEAK", id="vendor-optimizer"),
    ),
)
def test_should_reject_bound_hip_program_when_one_boundary_is_crossed(
    tmp_path: Path, appended: str, expected_suffix: str
) -> None:
    # Given: an otherwise lawful bound kernel with one adjacent boundary violation
    root = _fixture((tmp_path / "repo").resolve())
    _write_source(root, _PROGRAM, _HEADER + _KERNEL + appended)
    # When: the C++ scan applies the synthetic cpp_hip binding
    observed = _bound_scan(root, _PROGRAM)
    # Then: exactly the dedicated ARCH-001 rule rejects it
    assert observed
    assert set(observed) == {f"MCORE_OPTIMIZER_DEVICE_{expected_suffix}"}


_FUNCTOR_PROGRAM = (
    "#include <hip/hip_runtime.h>\n"
    "#include <cstdint>\n"
    "namespace kamerton::hip::optimizer::device_program {\n"
    "struct UpdateParameter final {\n"
    "  float* parameter;\n"
    "  __device__ void operator()(std::uint64_t element) const { parameter[element] = 0.0F; }\n"
    "};\n"
    "template <typename ElementProgram>\n"
    "__global__ void run_element_program(ElementProgram program, std::uint64_t count) {\n"
    "  const std::uint64_t element = (blockIdx.x * blockDim.x) + threadIdx.x;\n"
    "  if (element < count) { program(element); }\n"
    "}\n"
    "}  // namespace kamerton::hip::optimizer::device_program\n"
)
_FUNCTOR_BINDINGS = (
    _BINDING,
    f"{_PROGRAM.as_posix()}#kamerton::hip::optimizer::device_program::run_element_program",
)
_FUNCTOR_ADAPTER = (
    "#include <hip/hip_runtime.h>\n"
    '#include "../optimizer/device_program/adamw32_step.hip"\n'
    "void launch(float* parameter, std::uint64_t count, hipStream_t stream) {\n"
    "  const device_program::UpdateParameter entry{parameter};\n"
    "  device_program::run_element_program<device_program::UpdateParameter>\n"
    "      <<<1, 64, 0U, stream>>>(entry, count);\n"
    "}\n"
)


def test_should_pass_functor_program_when_generic_launcher_is_registered(
    tmp_path: Path,
) -> None:
    # Given: a closed functor plus a registered generic launcher, launched by static names
    root = _fixture((tmp_path / "repo").resolve())
    _write_source(root, _PROGRAM, _FUNCTOR_PROGRAM)
    _write_source(root, _ADAPTER, _FUNCTOR_ADAPTER)
    # When: the C++ scan applies both synthetic cpp_hip bindings
    observed = _bound_scan(root, _PROGRAM, _ADAPTER, bindings=_FUNCTOR_BINDINGS)
    # Then: the functor idiom shared with the Kokkos consumer is admitted
    assert observed == ()


@pytest.mark.parametrize(
    ("program", "adapter", "bindings"),
    (
        pytest.param(
            _FUNCTOR_PROGRAM, _FUNCTOR_ADAPTER, (_BINDING,), id="unregistered-generic-launcher"
        ),
        pytest.param(
            _HEADER + "__device__ void UpdateParameter(float* value) { value[0] = 0.0F; }\n",
            "void launch() { device_program::UpdateParameter; }\n",
            (_BINDING,),
            id="device-function-is-no-program-unit",
        ),
        pytest.param(
            _FUNCTOR_PROGRAM,
            "namespace program = ::kamerton::hip::optimizer::device_program;\n"
            + _FUNCTOR_ADAPTER.replace("device_program::", "program::"),
            _FUNCTOR_BINDINGS,
            id="adapter-names-program-only-through-alias",
        ),
    ),
)
def test_should_reject_hip_program_units_when_static_binding_is_incomplete(
    tmp_path: Path, program: str, adapter: str, bindings: tuple[str, ...]
) -> None:
    # Given: a program/adapter pair whose registered units are not exactly and statically bound
    root = _fixture((tmp_path / "repo").resolve())
    _write_source(root, _PROGRAM, program)
    _write_source(root, _ADAPTER, adapter)
    # When: the C++ scan applies the synthetic cpp_hip bindings
    observed = _bound_scan(root, _PROGRAM, _ADAPTER, bindings=bindings)
    # Then: the scope rule refuses the unregistered or unresolvable program unit
    assert observed
    assert set(observed) == {"MCORE_OPTIMIZER_DEVICE_SCOPE"}


def test_should_reject_bound_hip_kernel_when_adapter_does_not_name_it(tmp_path: Path) -> None:
    # Given: a bound kernel whose adapter launches no statically named program
    root = _fixture((tmp_path / "repo").resolve())
    _write_source(root, _PROGRAM, _HEADER + _KERNEL)
    _write_source(root, _ADAPTER, "void launch() {}\n")
    # When: the C++ scan applies the synthetic cpp_hip binding
    observed = _bound_scan(root, _PROGRAM, _ADAPTER)
    # Then: the static adapter binding is required
    assert observed == ("MCORE_OPTIMIZER_DEVICE_SCOPE",)


@pytest.mark.parametrize(
    "source",
    (
        pytest.param("#include <hip/hip_runtime.h>\n", id="runtime-header"),
        pytest.param('#include "hip/hip_runtime_api.h"\n', id="runtime-api-header"),
        pytest.param("#include <Kokkos_Core.hpp>\n", id="kokkos-header"),
        pytest.param('#include "../backend/hip_device_executor.hpp"\n', id="adapter-include"),
        pytest.param('#include "device_program/adamw32_step.hip"\n', id="program-include"),
        pytest.param(
            "namespace kamerton::hip::optimizer { "
            "void wait() { (void)hipDeviceSynchronize(); } }\n",
            id="runtime-call-in-own-namespace",
        ),
        pytest.param("using Allocate = decltype(&::hipMalloc);\n", id="runtime-alias"),
        pytest.param("namespace kamerton::hip { using ::hipStream_t; }\n", id="re-export"),
        pytest.param("hip::optimizer::State state;\n", id="unqualified-engine-namespace"),
    ),
)
def test_should_reject_cpp_hip_host_optimizer_when_runtime_or_program_is_imported(
    tmp_path: Path, source: str
) -> None:
    # Given: one cpp_hip host optimizer source importing, aliasing or re-exporting a forbidden unit
    root = _fixture((tmp_path / "repo").resolve())
    _write_source(root, _HOST_ROOT / "state.cpp", source)
    # When: the full gate checks it
    observed = _rule_ids(root)
    # Then: host import fails closed
    assert observed
    assert set(observed) == {"MCORE_OPTIMIZER_DEVICE_HOST_IMPORT"}


@pytest.mark.parametrize(
    "source",
    (
        pytest.param("namespace kamerton::hip::optimizer {}\n", id="nested-definition"),
        pytest.param("::kamerton::hip::optimizer::State state;\n", id="global-qualified"),
        pytest.param("namespace kamerton ::\n  hip::optimizer {}\n", id="split-qualifier"),
    ),
)
def test_should_pass_cpp_hip_host_optimizer_when_it_names_its_own_engine_namespace(
    tmp_path: Path, source: str
) -> None:
    # Given: backend-free host source qualified by cpp_hip's own kamerton::hip namespace
    root = _fixture((tmp_path / "repo").resolve())
    _write_source(root, _HOST_ROOT / "state.cpp", source)
    # When: the full gate checks it
    result = check_manual_core(root)
    # Then: the engine namespace is not mistaken for the HIP runtime
    assert result.findings == ()


def test_should_keep_hip_namespace_forbidden_when_kokkos_host_names_it(tmp_path: Path) -> None:
    # Given: cpp_kokkos host source naming the cpp_hip engine namespace
    root = _fixture((tmp_path / "repo").resolve())
    kokkos_host = Path("src/cpp/kokkos/source/optimizer/state.cpp")
    _write_source(root, kokkos_host, "namespace kamerton::hip {}\n")
    # When: the full gate checks it
    observed = _rule_ids(root)
    # Then: only a role's own engine qualifier is exempt
    assert observed == ("MCORE_OPTIMIZER_DEVICE_HOST_IMPORT",)


def test_should_pass_cpp_hip_adapter_when_it_owns_runtime_launch_and_vendor_gemm(
    tmp_path: Path,
) -> None:
    # Given: an cpp_hip adapter using the HIP runtime, a launch and the rocBLAS GEMM provider
    root = _fixture((tmp_path / "repo").resolve())
    _write_source(root, _ADAPTER, _ADAPTER_SOURCE)
    # When: the full gate checks it
    result = check_manual_core(root)
    # Then: adapter-owned vendor machinery is not optimizer policy
    assert result.findings == ()


@pytest.mark.parametrize(
    ("source", "expected_rule"),
    (
        pytest.param(
            "void adopt(const OptimizerState& state);\n",
            "MCORE_OPTIMIZER_DEVICE_POLICY_LEAK",
            id="optimizer-state",
        ),
        pytest.param(
            "bool q8 = hybrid_blockwise_adamw8bit;\n",
            "MCORE_OPTIMIZER_DEVICE_POLICY_LEAK",
            id="q8-policy",
        ),
        pytest.param(
            "std::function<void()> program;\n",
            "MCORE_OPTIMIZER_DEVICE_PROGRAM_CYCLE",
            id="callable-program",
        ),
        pytest.param(
            'void* program = dlsym(nullptr, "update");\n',
            "MCORE_OPTIMIZER_DEVICE_PROGRAM_CYCLE",
            id="dynamic-symbol",
        ),
    ),
)
def test_should_reject_cpp_hip_adapter_when_policy_or_dynamic_program_leaks(
    tmp_path: Path, source: str, expected_rule: str
) -> None:
    # Given: one cpp_hip adapter source that interprets policy or accepts a dynamic program
    root = _fixture((tmp_path / "repo").resolve())
    _write_source(root, _ADAPTER, source)
    # When: the full gate checks it
    observed = _rule_ids(root)
    # Then: the dedicated rule rejects it
    assert observed == (expected_rule,)


def test_should_keep_kokkos_vendor_blas_rule_when_cpp_kokkos_adapter_names_rocblas(
    tmp_path: Path,
) -> None:
    # Given: an cpp_kokkos adapter naming rocBLAS, which the existing Kokkos rule rejects
    root = _fixture((tmp_path / "repo").resolve())
    _write_source(
        root, Path("src/cpp/kokkos/source/backend/gemm.cpp"), "#include <rocblas/rocblas.h>\n"
    )
    # When: the full gate checks it
    observed = _rule_ids(root)
    # Then: the cpp_hip adapter allowance does not widen the cpp_kokkos role
    assert observed == ("MCORE_OPTIMIZER_DEVICE_POLICY_LEAK",)
