"""Positive control and firing mutations for the manual-core gate."""

from __future__ import annotations

from pathlib import Path
from typing import cast

from ..gate_registry import load_engine_ids, load_json_object
from ._manual_core_scopes import OptimizerDeviceRole, load_scope_registry
from ._manual_core_scopes_native import required_optimizer_device_mutations
from .manual_core import check_manual_core

CONTROL_ID = "MCORE_CONTROL"
MUTATION_IDS = frozenset(
    {
        "MCORE_OPTIMIZER_DEVICE_HOST_IMPORT",
        "MCORE_OPTIMIZER_DEVICE_POLICY_LEAK",
        "MCORE_OPTIMIZER_DEVICE_PROGRAM_CYCLE",
        "MCORE_OPTIMIZER_DEVICE_SCOPE",
        "MCORE_PYTHON_JAX_BYPASS",
        "MCORE_RUST_BURN_BYPASS",
        "MCORE_TRITON_SUBSTITUTION",
    }
)

_POLICY_PATHS = (
    Path("spec/manual-core-exceptions.json"),
    Path("spec/manual-core-scopes.json"),
)
_MUTATION_SOURCES = {
    "MCORE_RUST_BURN_BYPASS": (
        Path("src/rust/educational/src/burn_bypass.rs"),
        "use burn::tensor::Tensor;\n",
    ),
    "MCORE_PYTHON_JAX_BYPASS": (
        Path("src/python/other_engine/jax_bypass.py"),
        "import jax\n\ndef derive(value: object) -> object:\n    return jax.grad(value)\n",
    ),
    "MCORE_OPTIMIZER_DEVICE_SCOPE": (
        Path("src/python/other/src/borrowed/optimizer/device_program/update.py"),
        "import triton.language as tl\n\ndef update(value: object) -> object:\n"
        "    return tl.load(value)\n",
    ),
    "MCORE_OPTIMIZER_DEVICE_HOST_IMPORT": (
        Path("src/python/triton/src/kamerton_triton/optimizer/state.py"),
        "import triton.language as compiler_language\n\nDEVICE_DTYPE = compiler_language.float32\n",
    ),
    "MCORE_OPTIMIZER_DEVICE_POLICY_LEAK": (
        Path("src/python/triton/src/kamerton_triton/optimizer/device_program/update.py"),
        "import triton as compiler\n\nVENDOR_OPTIMIZER = compiler.optim.AdamW\n",
    ),
    "MCORE_OPTIMIZER_DEVICE_PROGRAM_CYCLE": (
        Path("src/python/triton/src/kamerton_triton/optimizer/device_program/update.py"),
        "from kamerton_triton._internal import torch_backend\n\n"
        "DEVICE = torch_backend.selected_device\n",
    ),
    "MCORE_TRITON_SUBSTITUTION": (
        Path("src/python/triton/src/kamerton_triton/kernels/substitution.py"),
        "import torch\n\ndef multiply(left: object, right: object) -> object:\n"
        "    return torch.matmul(left, right)\n",
    ),
}

_HIP_SOURCE = Path("src/cpp/hip/source")
_HIP_PROGRAM = _HIP_SOURCE / "optimizer/device_program/update.hip"
_HIP_KERNEL = "__global__ void UpdateParameter(float* value) { value[threadIdx.x] = 0.0F; }\n"
_HIP_ALLOCATION = "void allocate(void** value) { (void)hipMalloc(value, sizeof(float)); }\n"
# An unregistered functor launched through a generic program kernel borrows the exception.
_HIP_UNREGISTERED_LAUNCH = (
    "void launch(float* value, hipStream_t stream) {\n"
    "  device_program::run_element_program<device_program::UnregisteredUpdate>\n"
    "      <<<1, 1, 0U, stream>>>(device_program::UnregisteredUpdate{value}, 1U);\n}\n"
)
# Each C++ consumer owns its fixtures: a role without its own cases fails closed, never borrowing
# another consumer's source layout. Every case must fire exactly its registered identifier.
_CPP_OPTIMIZER_DEVICE_MUTATIONS: dict[str, dict[str, tuple[tuple[Path, str], ...]]] = {
    "cpp_hip": {
        "MCORE_OPTIMIZER_DEVICE_SCOPE": (
            (_HIP_PROGRAM, "#include <hip/hip_runtime.h>\n" + _HIP_KERNEL),
            (_HIP_SOURCE / "backend/optimizer_launch.hip", _HIP_UNREGISTERED_LAUNCH),
        ),
        "MCORE_OPTIMIZER_DEVICE_HOST_IMPORT": (
            (_HIP_SOURCE / "optimizer/state_mutation.cpp", "#include <hip/hip_runtime.h>\n"),
        ),
        "MCORE_OPTIMIZER_DEVICE_POLICY_LEAK": (
            (
                _HIP_SOURCE / "backend/optimizer_policy.cpp",
                "void adopt(const kamerton::hip::optimizer::OptimizerState& state);\n",
            ),
            (_HIP_PROGRAM, "#include <hip/hip_runtime.h>\n#include <rocblas/rocblas.h>\n"),
        ),
        "MCORE_OPTIMIZER_DEVICE_PROGRAM_CYCLE": (
            (
                _HIP_PROGRAM,
                '#include <hip/hip_runtime.h>\n#include "../../backend/hip_device_executor.hpp"\n',
            ),
            (_HIP_PROGRAM, "#include <hip/hip_runtime.h>\n" + _HIP_KERNEL + _HIP_ALLOCATION),
        ),
    },
    "cpp_kokkos": {
        "MCORE_OPTIMIZER_DEVICE_SCOPE": (
            (
                Path("src/cpp/other/source/optimizer/device_program/update.hpp"),
                "#include <Kokkos_Core.hpp>\nstruct Update final {};\n",
            ),
        ),
        "MCORE_OPTIMIZER_DEVICE_HOST_IMPORT": (
            (Path("src/cpp/kokkos/source/optimizer/foreign.cpp"), "#include <Kokkos_Core.hpp>\n"),
        ),
        "MCORE_OPTIMIZER_DEVICE_POLICY_LEAK": (
            (
                Path("src/cpp/kokkos/source/optimizer/device_program/adamw32_state.hpp"),
                "#include <Kokkos_Core.hpp>\n"
                "namespace kamerton::kokkos::optimizer::device_program {\n"
                "template <typename T> struct ValidateFinite final {};\n"
                "Kokkos::Experimental::AdamW vendor_optimizer;\n}\n",
            ),
        ),
        "MCORE_OPTIMIZER_DEVICE_PROGRAM_CYCLE": (
            (
                Path("src/cpp/kokkos/source/optimizer/device_program/adamw32_state.hpp"),
                "#include <Kokkos_Core.hpp>\n"
                '#include "../../backend/optimizer_device_port.hpp"\n'
                "namespace kamerton::kokkos::optimizer::device_program {\n"
                "template <typename T> struct ValidateFinite final {};\n}\n",
            ),
        ),
    },
}


_MOJO_OPTIMIZER_DEVICE_MUTATIONS = {
    "MCORE_OPTIMIZER_DEVICE_SCOPE": (
        Path("src/mojo/borrowed/optimizer/device_program/update.mojo"),
        "from std.gpu import thread_idx\n\ndef update():\n    return thread_idx.x\n",
    ),
    "MCORE_OPTIMIZER_DEVICE_HOST_IMPORT": (
        Path("src/mojo/kamerton_mojo/optimizer/state.mojo"),
        "from max.gpu.host import DeviceBuffer as ResidentBuffer\n",
    ),
    "MCORE_OPTIMIZER_DEVICE_POLICY_LEAK": (
        Path("src/mojo/kamerton_mojo/engine/_internal/vendor_policy.mojo"),
        "from max.nn.optimizer import AdamW\n\ncomptime POLICY = AdamW\n",
    ),
    "MCORE_OPTIMIZER_DEVICE_PROGRAM_CYCLE": (
        Path("src/mojo/kamerton_mojo/optimizer/device_program/max_gpu_adamw32.mojo"),
        "from kamerton_mojo.engine._internal.max_gpu_adamw32_adapter import "
        "enqueue_max_gpu_adamw32_parameter\n\ndef invoke_adapter():\n"
        "    enqueue_max_gpu_adamw32_parameter()\n",
    ),
}


def _copy_native_source(repository_root: Path, fixture_root: Path, source: Path) -> None:
    if source.resolve(strict=True) != source or not source.is_file():
        raise ValueError("native mutation source must be a regular unaliased file")
    destination = fixture_root / source.relative_to(repository_root)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(source.read_bytes())


def _copy_registered_native_sources(repository_root: Path, fixture_root: Path) -> None:
    roots = {"rust_cubecl": "src/rust/cubecl/src", "rust_burn": "src/rust/burn/src"}
    for role in load_scope_registry(repository_root).optimizer_device_roles:
        if role.projection_id == "julia":
            for path in role.explicit_source_files:
                _copy_native_source(repository_root, fixture_root, repository_root / path)
            continue
        logical_root = roots.get(role.engine_id)
        if logical_root is None:
            continue
        for source in (repository_root / logical_root).rglob("*.rs"):
            _copy_native_source(repository_root, fixture_root, source)
        # Existing native host-import controls own a clean policy unit in the fixture.
        policy = fixture_root / logical_root / "optimizer/policy.rs"
        if not policy.exists():
            policy.parent.mkdir(parents=True, exist_ok=True)
            policy.write_text("fn policy() {}\n", encoding="utf-8")
            facade = fixture_root / logical_root / "optimizer.rs"
            original = facade.read_text(encoding="utf-8")
            facade.write_text(original + "\nmod policy;\n", encoding="utf-8")


def _copy_engine_documents(repository_root: Path, fixture_root: Path) -> None:
    registry = repository_root / "spec/engines.json"
    load_engine_ids(registry, repository_root=repository_root)
    document = load_json_object(registry)
    engines = cast(list[dict[str, object]], document["engines"])
    for engine in engines:
        references = cast(dict[str, str], engine.get("documentation", {}))
        for reference in sorted(set(references.values())):
            destination = fixture_root / reference
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes((repository_root / reference).read_bytes())


def _copy_policy(repository_root: Path, fixture_root: Path) -> Path:
    root = fixture_root.resolve(strict=True)
    paths: tuple[Path, ...] = _POLICY_PATHS
    if (repository_root / "spec/engines.json").exists():
        paths = (*paths, Path("spec/engines.json"), Path("spec/decisions/ARCH-001.json"))
    for logical_path in paths:
        destination = root / logical_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes((repository_root / logical_path).read_bytes())
    if (repository_root / "spec/engines.json").exists():
        _copy_engine_documents(repository_root, root)
    _copy_registered_native_sources(repository_root, root)
    return root


def run_control(repository_root: Path) -> None:
    """Require the checked-in repository source state to pass the active gate."""

    result = check_manual_core(repository_root.resolve(strict=True))
    if result.status != "passed":
        observed = result.findings[0].rule_id if result.findings else result.status
        raise ValueError(f"manual-core clean control failed: {observed}")


def _run_source(
    repository_root: Path,
    mutation_id: str,
    fixture_root: Path,
    logical_path: Path,
    source: str,
) -> str:
    root = _copy_policy(repository_root.resolve(strict=True), fixture_root)
    path = root / logical_path
    path.parent.mkdir(parents=True, exist_ok=True)
    if logical_path.parts[:2] == ("src", "rust") and path.exists():
        # Keep the copied native module declarations; the exact control is additive.
        source = path.read_text(encoding="utf-8") + "\n" + source
    path.write_text(source, encoding="utf-8")
    result = check_manual_core(root)
    observed = tuple(finding.rule_id for finding in result.findings)
    return mutation_id if observed and set(observed) == {mutation_id} else "NOT_REJECTED"


def _python_optimizer_device_mutation(
    role: OptimizerDeviceRole,
    mutation_id: str,
    fallback: tuple[Path, str],
) -> tuple[Path, str]:
    family_id = role.engine_id
    if mutation_id == "MCORE_OPTIMIZER_DEVICE_SCOPE":
        source_parent = "src/iree" if family_id == "python_iree" else "src/python"
        return Path(source_parent) / "unassigned/optimizer/device_program/update.py", "pass\n"
    if mutation_id == "MCORE_OPTIMIZER_DEVICE_HOST_IMPORT":
        return (
            Path(role.host_optimizer_selector.roots[0]) / "state.py",
            "import triton.language as compiler_language\n",
        )
    if not role.device_program_selector.roots:
        raise ValueError(f"{family_id} lacks device_program_selector roots for {mutation_id}")
    program = Path(role.device_program_selector.roots[0])
    if mutation_id == "MCORE_OPTIMIZER_DEVICE_POLICY_LEAK":
        return (
            program / "update.py",
            fallback[1] if family_id == "python_triton" else "from torch.optim import AdamW\n",
        )
    if mutation_id == "MCORE_OPTIMIZER_DEVICE_PROGRAM_CYCLE":
        return program / "update.py", "from .._internal import adapter\n"
    raise KeyError(mutation_id)


def _cpp_optimizer_device_cases(family_id: str, mutation_id: str) -> tuple[tuple[Path, str], ...]:
    return _CPP_OPTIMIZER_DEVICE_MUTATIONS.get(family_id, {}).get(mutation_id, ())


def _julia_optimizer_device_cases(family_id: str, mutation_id: str) -> tuple[tuple[Path, str], ...]:
    if family_id != "julia":
        return ()
    root = Path("src/julia/Kamerton")
    program = root / "src/compute/optimizer/compute_optimizer.jl"
    forbidden_import = "import Reactant as Runtime\nRuntime.forbidden_runtime_call()\n"
    controls = {
        "MCORE_OPTIMIZER_DEVICE_SCOPE": (program, forbidden_import),
        "MCORE_OPTIMIZER_DEVICE_HOST_IMPORT": (
            root / "src/runner/training/cpu_blas_optimizer_executor.jl",
            forbidden_import,
        ),
        "MCORE_OPTIMIZER_DEVICE_POLICY_LEAK": (
            root / "ext/runner/reactant_runner_training.jl",
            "using Optimisers: AdamW\nconst POLICY = AdamW\n",
        ),
        "MCORE_OPTIMIZER_DEVICE_PROGRAM_CYCLE": (
            program,
            'include("../../../ext/runner/reactant_runner_training.jl")\n',
        ),
    }
    return (controls[mutation_id],)


def _rust_optimizer_device_cases(family_id: str, mutation_id: str) -> tuple[tuple[Path, str], ...]:
    engine = {"rust_cubecl": "cubecl", "rust_burn": "burn"}.get(family_id)
    if engine is None:
        return ()
    root = Path(f"src/rust/{engine}/src")
    controls = {
        "rust_cubecl": (
            ("backend_adapter/optimizer.rs", "#[cube] fn step() {}\n"),
            ("optimizer/policy.rs", "use cubecl::prelude::Runtime;\n"),
            ("backend_adapter/optimizer.rs", "use crate::optimizer::OptimizerState;\n"),
            ("optimizer/device_program.rs", "use crate::backend_adapter::optimizer::bind;\n"),
        ),
        "rust_burn": (
            ("optimizer/device_program.rs", "use crate::backend_adapter::optimizer;\n"),
            ("optimizer/policy.rs", "use burn::tensor::Tensor;\n"),
            ("backend_adapter/optimizer.rs", "fn bad(){ OptimizerState::new(); }\n"),
            ("optimizer/device_program.rs", "fn bad(){ value.into_data(); }\n"),
        ),
    }
    suffixes = ("SCOPE", "HOST_IMPORT", "POLICY_LEAK", "PROGRAM_CYCLE")
    path, source = controls[family_id][
        suffixes.index(mutation_id.removeprefix("MCORE_OPTIMIZER_DEVICE_"))
    ]
    return ((root / path, source),)


def _cases_fire(
    repository_root: Path,
    mutation_id: str,
    fixture: Path,
    cases: tuple[tuple[Path, str], ...],
) -> bool:
    for case_number, (logical_path, source) in enumerate(cases, 1):
        case_root = fixture if len(cases) == 1 else fixture / f"case-{case_number}"
        case_root.mkdir(exist_ok=True)
        observed = _run_source(repository_root, mutation_id, case_root, logical_path, source)
        if observed != mutation_id:
            return False
    return bool(cases)


def _optimizer_device_cases(
    role: OptimizerDeviceRole, mutation_id: str, fallback: tuple[Path, str]
) -> tuple[tuple[Path, str], ...]:
    if role.projection_id == "cpp":
        return _cpp_optimizer_device_cases(role.engine_id, mutation_id)
    if role.projection_id == "mojo":
        return (_MOJO_OPTIMIZER_DEVICE_MUTATIONS[mutation_id],)
    if role.projection_id == "julia":
        return _julia_optimizer_device_cases(role.engine_id, mutation_id)
    if role.projection_id == "rust":
        return _rust_optimizer_device_cases(role.engine_id, mutation_id)
    if role.projection_id in {"python", "stablehlo_iree"}:
        return (_python_optimizer_device_mutation(role, mutation_id, fallback),)
    return ()


def run_mutation(repository_root: Path, mutation_id: str, fixture_root: Path) -> str:
    """Execute an isolated control for every admitted optimizer-device consumer."""

    mutation = _MUTATION_SOURCES.get(mutation_id)
    if mutation is None:
        return "NOT_REJECTED"
    if not mutation_id.startswith("MCORE_OPTIMIZER_DEVICE_"):
        return _run_source(repository_root, mutation_id, fixture_root, *mutation)
    required_mutations = required_optimizer_device_mutations(repository_root)
    exercised = False
    for role in load_scope_registry(repository_root).optimizer_device_roles:
        role_required = required_mutations.get(role.engine_id)
        if role_required is None:
            return "NOT_REJECTED"
        if mutation_id not in role_required:
            continue
        exercised = True
        fixture = fixture_root / role.engine_id
        fixture.mkdir()
        cases = _optimizer_device_cases(role, mutation_id, mutation)
        if not _cases_fire(repository_root, mutation_id, fixture, cases):
            return "NOT_REJECTED"
    return mutation_id if exercised else "NOT_REJECTED"


__all__ = ["CONTROL_ID", "MUTATION_IDS", "run_control", "run_mutation"]
