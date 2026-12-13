"""Native optimizer roles authenticated against the actual registered source cut."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

from kamerton_build.strict_json import load_unique_json

from ..gate_registry import load_engine_ids

_MOJO_DEVICE_PROGRAM_ROOT = "src/mojo/kamerton_mojo/optimizer/device_program"
_EXPECTED_MOJO_OPTIMIZER_DEVICE_ROLE = (
    "mojo",
    "mojo",
    (),
    ("src/mojo/kamerton_mojo/optimizer",),
    (),
    (_MOJO_DEVICE_PROGRAM_ROOT,),
    (),
    ("src/mojo/kamerton_mojo/engine/_internal",),
    ("max.gpu.barrier", "max.gpu.block_dim", "max.gpu.block_idx", "max.gpu.thread_idx"),
    ("max.gpu",),
    (
        f"{_MOJO_DEVICE_PROGRAM_ROOT}/max_gpu_adamw32.mojo#fill_fp32_device_kernel",
        f"{_MOJO_DEVICE_PROGRAM_ROOT}/max_gpu_adamw32.mojo#fill_uint64_device_kernel",
        f"{_MOJO_DEVICE_PROGRAM_ROOT}/max_gpu_adamw32.mojo#advance_adamw32_products_device_kernel",
        f"{_MOJO_DEVICE_PROGRAM_ROOT}/max_gpu_adamw32.mojo#"
        "advance_adamw32_update_count_device_kernel",
        f"{_MOJO_DEVICE_PROGRAM_ROOT}/max_gpu_adamw32.mojo#adamw32_parameter_device_kernel",
        f"{_MOJO_DEVICE_PROGRAM_ROOT}/max_gpu_optimizer_reset.mojo#"
        "validate_reset_fp32_state_device_kernel",
        f"{_MOJO_DEVICE_PROGRAM_ROOT}/max_gpu_optimizer_reset.mojo#reset_parameter_device_kernel",
        f"{_MOJO_DEVICE_PROGRAM_ROOT}/max_gpu_optimizer_reset.mojo#reset_fp32_moment_device_kernel",
        f"{_MOJO_DEVICE_PROGRAM_ROOT}/max_gpu_optimizer_reset.mojo#"
        "reset_cohort_products_device_kernel",
        f"{_MOJO_DEVICE_PROGRAM_ROOT}/max_gpu_optimizer_reset.mojo#"
        "decode_reset_q8_moment_device_kernel",
        f"{_MOJO_DEVICE_PROGRAM_ROOT}/max_gpu_optimizer_reset.mojo#"
        "encode_reset_q8_moment_device_kernel",
        f"{_MOJO_DEVICE_PROGRAM_ROOT}/max_gpu_q8_optimizer.mojo#fill_uint8_device_kernel",
        f"{_MOJO_DEVICE_PROGRAM_ROOT}/max_gpu_q8_optimizer.mojo#validate_q8_moment_device_kernel",
        f"{_MOJO_DEVICE_PROGRAM_ROOT}/max_gpu_q8_optimizer.mojo#"
        "hybrid_q8_adamw_parameter_device_kernel",
        f"{_MOJO_DEVICE_PROGRAM_ROOT}/max_gpu_q8_optimizer.mojo#encode_q8_moment_device_kernel",
        f"{_MOJO_DEVICE_PROGRAM_ROOT}/max_gpu_gradient_identity.mojo#"
        "gradient_payload_crc_device_kernel",
    ),
)
_EXPECTED_PYTHON_TRITON_OPTIMIZER_DEVICE_ROLE = (
    "python_triton",
    "python",
    (),
    ("src/python/triton/src/kamerton_triton/optimizer",),
    (),
    ("src/python/triton/src/kamerton_triton/optimizer/device_program",),
    (),
    ("src/python/triton/src/kamerton_triton/_internal",),
    ("triton.jit", "triton.language"),
    ("torch", "triton", "jax", "iree"),
    (
        "src/python/triton/src/kamerton_triton/optimizer/device_program/codebook_data.py",
        "src/python/triton/src/kamerton_triton/optimizer/device_program/programs.py",
        "src/python/triton/src/kamerton_triton/optimizer/device_program/reset_programs.py",
    ),
)
_EXPECTED_CPP_HIP_OPTIMIZER_DEVICE_ROLE = (
    "cpp_hip",
    "cpp",
    (),
    ("src/cpp/hip/source/optimizer",),
    (),
    ("src/cpp/hip/source/optimizer/device_program",),
    (),
    ("src/cpp/hip/source/backend",),
    ("hip/hip_runtime.h",),
    ("hip", "hip/hip_runtime.h", "hip/hip_runtime_api.h", "Kokkos"),
    (
        "src/cpp/hip/source/optimizer/device_program/adamw32_program.hpp#"
        "kamerton::hip::optimizer::device_program::AdvanceCohortProducts",
        "src/cpp/hip/source/optimizer/device_program/adamw32_program.hpp#"
        "kamerton::hip::optimizer::device_program::UpdateBinary32MomentParameter",
        "src/cpp/hip/source/optimizer/device_program/adamw32_program.hpp#"
        "kamerton::hip::optimizer::device_program::run_element_program",
        "src/cpp/hip/source/optimizer/device_program/hybrid_q8_program.hpp#"
        "kamerton::hip::optimizer::device_program::UpdateHybridQ8Block",
        "src/cpp/hip/source/optimizer/device_program/hybrid_q8_program.hpp#"
        "kamerton::hip::optimizer::device_program::run_block_program",
        "src/cpp/hip/source/optimizer/device_program/reset_program.hpp#"
        "kamerton::hip::optimizer::device_program::ResetCohortProducts",
        "src/cpp/hip/source/optimizer/device_program/reset_program.hpp#"
        "kamerton::hip::optimizer::device_program::ResetBinary32MomentParameter",
        "src/cpp/hip/source/optimizer/device_program/reset_program.hpp#"
        "kamerton::hip::optimizer::device_program::ResetHybridQ8Block",
    ),
)
_EXPECTED_CPP_KOKKOS_OPTIMIZER_DEVICE_ROLE = (
    "cpp_kokkos",
    "cpp",
    (),
    ("src/cpp/kokkos/source/optimizer",),
    (),
    ("src/cpp/kokkos/source/optimizer/device_program",),
    (),
    ("src/cpp/kokkos/source/backend",),
    ("Kokkos_Core.hpp", "Kokkos_MathematicalFunctions.hpp"),
    ("Kokkos", "Kokkos_Core.hpp", "Kokkos_MathematicalFunctions.hpp", "hip"),
    (
        "src/cpp/kokkos/source/optimizer/device_program/adamw32_state.hpp#"
        "kamerton::kokkos::optimizer::device_program::ValidateFinite",
        "src/cpp/kokkos/source/optimizer/device_program/adamw32_step.hpp#"
        "kamerton::kokkos::optimizer::device_program::AdvanceCohortProducts",
        "src/cpp/kokkos/source/optimizer/device_program/adamw32_step.hpp#"
        "kamerton::kokkos::optimizer::device_program::UpdateParameter",
        "src/cpp/kokkos/source/optimizer/device_program/q8_codebook_words.hpp#"
        "kamerton::kokkos::optimizer::device_program::MaterializeQ8Codebook",
        "src/cpp/kokkos/source/optimizer/device_program/hybrid_q8.hpp#"
        "kamerton::kokkos::optimizer::device_program::UpdateHybridQ8Block",
        "src/cpp/kokkos/source/optimizer/device_program/reset_state.hpp#"
        "kamerton::kokkos::optimizer::device_program::CopyParameter",
        "src/cpp/kokkos/source/optimizer/device_program/reset_state.hpp#"
        "kamerton::kokkos::optimizer::device_program::CopyFp32Moments",
        "src/cpp/kokkos/source/optimizer/device_program/reset_state.hpp#"
        "kamerton::kokkos::optimizer::device_program::CopyQ8Moments",
        "src/cpp/kokkos/source/optimizer/device_program/reset_state.hpp#"
        "kamerton::kokkos::optimizer::device_program::CopyCohortProducts",
        "src/cpp/kokkos/source/optimizer/device_program/reset_state.hpp#"
        "kamerton::kokkos::optimizer::device_program::ResetFp32Slice",
        "src/cpp/kokkos/source/optimizer/device_program/reset_state.hpp#"
        "kamerton::kokkos::optimizer::device_program::ResetParameterSlice",
        "src/cpp/kokkos/source/optimizer/device_program/reset_state.hpp#"
        "kamerton::kokkos::optimizer::device_program::ReencodeResetQ8Blocks",
        "src/cpp/kokkos/source/optimizer/device_program/reset_state.hpp#"
        "kamerton::kokkos::optimizer::device_program::ResetCohortProducts",
    ),
)
_EXPECTED_PYTHON_IREE_OPTIMIZER_DEVICE_ROLE = (
    "python_iree",
    "stablehlo_iree",
    (),
    ("src/python/iree/src/kamerton_iree/optimizer",),
    (),
    (),
    (),
    ("src/python/iree/src/kamerton_iree/_internal",),
    (),
    ("iree", "torch", "triton", "jax"),
    (),
)
_ALL_OPTIMIZER_DEVICE_MUTATIONS = (
    "MCORE_OPTIMIZER_DEVICE_SCOPE",
    "MCORE_OPTIMIZER_DEVICE_HOST_IMPORT",
    "MCORE_OPTIMIZER_DEVICE_POLICY_LEAK",
    "MCORE_OPTIMIZER_DEVICE_PROGRAM_CYCLE",
)
_PYTHON_IREE_OPTIMIZER_DEVICE_MUTATIONS = (
    "MCORE_OPTIMIZER_DEVICE_SCOPE",
    "MCORE_OPTIMIZER_DEVICE_HOST_IMPORT",
)
_EXPECTED_PYTHON_JAX_OPTIMIZER_DEVICE_ROLE = (
    "python_jax",
    "python",
    (),
    ("src/python/jax/src/kamerton_jax/optimizer",),
    (),
    ("src/python/jax/src/kamerton_jax/optimizer/device_program",),
    (),
    ("src/python/jax/src/kamerton_jax/_internal",),
    ("jax.numpy", "jax.lax"),
    ("torch", "triton", "jax", "iree"),
    (
        "src/python/jax/src/kamerton_jax/optimizer/device_program/__init__.py",
        "src/python/jax/src/kamerton_jax/optimizer/device_program/codebook_data.py",
        "src/python/jax/src/kamerton_jax/optimizer/device_program/programs.py",
        "src/python/jax/src/kamerton_jax/optimizer/device_program/reset_programs.py",
    ),
)
_STATIC_OPTIMIZER_ROLES = (
    _EXPECTED_CPP_HIP_OPTIMIZER_DEVICE_ROLE,
    _EXPECTED_CPP_KOKKOS_OPTIMIZER_DEVICE_ROLE,
    _EXPECTED_PYTHON_TRITON_OPTIMIZER_DEVICE_ROLE,
)
_REGISTERED_PYTHON_OPTIMIZER_ROLES = (
    _EXPECTED_PYTHON_IREE_OPTIMIZER_DEVICE_ROLE,
    _EXPECTED_PYTHON_JAX_OPTIMIZER_DEVICE_ROLE,
)

_CUBE_ROOT = "src/rust/cubecl/src"
_BURN_ROOT = "src/rust/burn/src"
NATIVE_OPTIMIZER_ROLES: tuple[tuple[object, ...], ...] = (
    (
        "rust_cubecl",
        "rust",
        (f"{_CUBE_ROOT}/optimizer.rs",),
        (f"{_CUBE_ROOT}/optimizer",),
        tuple(
            f"{_CUBE_ROOT}/optimizer/{name}.rs"
            for name in (
                "device_program",
                "device_codec_program",
                "device_reset_program",
                "device_status_program",
            )
        ),
        (),
        (f"{_CUBE_ROOT}/backend_adapter/optimizer.rs",),
        (f"{_CUBE_ROOT}/backend_adapter/optimizer",),
        ("cubecl::prelude",),
        ("cubecl", "burn", "wgpu", "hip"),
        (),
    ),
    (
        "rust_burn",
        "rust",
        (f"{_BURN_ROOT}/optimizer.rs",),
        (f"{_BURN_ROOT}/optimizer",),
        (f"{_BURN_ROOT}/optimizer/device_program.rs",),
        (f"{_BURN_ROOT}/optimizer/device_program",),
        (f"{_BURN_ROOT}/backend_adapter/optimizer.rs",),
        (f"{_BURN_ROOT}/backend_adapter/optimizer",),
        tuple(
            f"burn::tensor::{name}" for name in ("Bool", "FloatDType", "Int", "IntDType", "Tensor")
        ),
        ("burn", "cubecl", "wgpu", "hip"),
        (),
    ),
)
_ENGINE_FAMILIES = {"rust_cubecl": "rust_cubecl", "rust_burn": "rust_burn"}
_ROLE_FIELDS = (
    "engine_id",
    "projection_id",
    "host_optimizer_selector",
    "device_program_selector",
    "adapter_selector",
    "device_permitted_compiler_namespaces",
    "host_forbidden_namespaces",
)


def _arch_engine_id(row: Mapping[str, Any]) -> str:
    return str(row.get("engine_id", ""))


def _arch_role(row: Mapping[str, Any]) -> tuple[object, ...]:
    parts: list[object] = [_arch_engine_id(row), row[_ROLE_FIELDS[1]]]
    for name in _ROLE_FIELDS[2:5]:
        selector = row[name]
        if not isinstance(selector, Mapping) or set(selector) != {"files", "roots"}:
            raise ValueError("native ARCH selector fields differ")
        parts.extend(tuple(selector[key]) for key in ("files", "roots"))
    parts.extend(tuple(row[name]) for name in _ROLE_FIELDS[5:])
    return (*parts, ())


def registered_native_optimizer_roles(root: Path) -> tuple[tuple[object, ...], ...]:
    """Require actual identities and the same exact ARCH owner/selector pairs before use."""

    registry = root / "spec/engines.json"
    if not registry.exists():
        return ()  # Isolated minimal registry fixtures have no engine composition.
    engines = frozenset(load_engine_ids(registry)).intersection(_ENGINE_FAMILIES)
    if not engines:
        return ()
    if "rust_burn" in engines and "rust_cubecl" not in engines:
        raise ValueError(
            "native optimizer engines are not the serial rust_cubecl then rust_burn cut"
        )
    document = cast(Mapping[str, Any], load_unique_json(root / "spec/decisions/ARCH-001.json"))
    ports = document["normative_value"]["optimizer_device_ports"]
    consumers = ports["consumers"]
    rows = ports["enforcement"]["consumer_path_roles"]
    selected = tuple(
        expected
        for expected in NATIVE_OPTIMIZER_ROLES
        if expected[0] in {_ENGINE_FAMILIES[engine] for engine in engines}
    )
    for expected in selected:
        family = expected[0]
        binding = next(engine for engine in engines if _ENGINE_FAMILIES[engine] == family)
        matching = [row for row in rows if _arch_engine_id(row) == family]
        admitted = [row for row in consumers if _arch_engine_id(row) == family]
        if (
            len(matching) != 1
            or len(admitted) != 1
            or admitted[0].get("registered_engine_binding") != binding
            or admitted[0].get("projection_id") != "rust"
            or tuple(admitted[0].get("compiler_language_imports", ())) != expected[8]
            or _arch_role(matching[0]) != expected
        ):
            raise ValueError(f"native optimizer {family} ARCH identity/selectors differ")
    return selected


def registered_julia_optimizer_roles(root: Path) -> tuple[tuple[object, ...], ...]:
    """Bind only registered Julia consumers to their exact protected source selectors."""

    registry = root / "spec/engines.json"
    if not registry.exists() and not registry.is_symlink():
        return ()
    if registry.is_symlink():
        raise ValueError("Julia optimizer identities must be regular source-bound files")
    if "julia" not in load_engine_ids(registry):
        return ()
    path = root / "spec/decisions/ARCH-001.json"
    if path.is_symlink() or not path.is_file():
        raise ValueError("Julia optimizer identities must be regular source-bound files")
    document = cast(Mapping[str, Any], load_unique_json(path))
    ports = document["normative_value"]["optimizer_device_ports"]
    consumers = [row for row in ports["consumers"] if _arch_engine_id(row) == "julia"]
    rows = [
        (index, row)
        for index, row in enumerate(ports["enforcement"]["consumer_path_roles"])
        if _arch_engine_id(row) == "julia"
    ]
    if len(consumers) != 1 or len(rows) != 1:
        raise ValueError("Julia optimizer consumer or path role is absent or duplicated")
    consumer = consumers[0]
    index, row = rows[0]
    pointer = f"/normative_value/optimizer_device_ports/enforcement/consumer_path_roles/{index}"
    if (
        consumer.get("registered_engine_binding") != "julia"
        or consumer.get("source_status") != "registered_device_optimizer_source_bound_at_admission"
        or consumer.get("projection_id") != "julia"
        or row["projection_id"] != "julia"
        or consumer.get("source_selector_pointer") != pointer
        or consumer.get("runtime_owner") != "backend_adapter"
        or consumer.get("compiler_language_imports") != ["Reactant.TracedRNumber"]
        or row["device_permitted_compiler_namespaces"] != consumer["compiler_language_imports"]
        or row["host_forbidden_namespaces"] != ["AMDGPU", "Reactant"]
    ):
        raise ValueError("Julia optimizer consumer identity or permissions differ")
    host_caller = "src/julia/Kamerton/src/runner/training/cpu_blas_optimizer_executor.jl"
    selectors = [row[key] for key in _ROLE_FIELDS[2:5]]
    if any(selector["roots"] or not selector["files"] for selector in selectors):
        raise ValueError("Julia optimizer requires explicit host, program and adapter files")
    paths = [path for selector in selectors for path in selector["files"]]
    if host_caller not in row["host_optimizer_selector"]["files"] or len(paths) != len(set(paths)):
        raise ValueError("Julia optimizer requires its OpenBLAS caller and distinct path roles")
    return ((*_arch_role(row)[:-1], tuple(row["device_program_selector"]["files"])),)


def _required_source_mutations(row: Mapping[str, Any]) -> tuple[str, ...]:
    raw = row.get("required_source_mutations")
    if (
        not isinstance(raw, list)
        or not raw
        or not all(isinstance(item, str) for item in raw)
        or len(raw) != len(set(raw))
        or not set(raw).issubset(_ALL_OPTIMIZER_DEVICE_MUTATIONS)
    ):
        raise ValueError("ARCH optimizer-device required_source_mutations differs")
    return tuple(cast(list[str], raw))


def required_optimizer_device_mutations(root: Path) -> Mapping[str, tuple[str, ...]]:
    """Return each consumer's authenticated required_source_mutations tuple from ARCH-001."""

    path = root / "spec/decisions/ARCH-001.json"
    if path.is_symlink() or not path.is_file():
        raise ValueError("ARCH-001 decision must be a regular source-bound file")
    document = cast(Mapping[str, Any], load_unique_json(path))
    rows = document["normative_value"]["optimizer_device_ports"]["enforcement"][
        "consumer_path_roles"
    ]
    result: dict[str, tuple[str, ...]] = {}
    for row in rows:
        engine_id = _arch_engine_id(row)
        if not engine_id or engine_id in result:
            raise ValueError("ARCH optimizer-device consumer_path_roles engine_id differs")
        result[engine_id] = _required_source_mutations(row)
    return result


def registered_python_optimizer_roles(root: Path) -> tuple[tuple[object, ...], ...]:
    """Authenticate registered IREE/JAX source roles alongside static optimizer roles."""
    registry = root / "spec/engines.json"
    path = root / "spec/decisions/ARCH-001.json"
    if not registry.exists() or registry.is_symlink() or path.is_symlink() or not path.is_file():
        raise ValueError("Python optimizer identities must be regular source-bound files")
    engines = frozenset(load_engine_ids(registry))
    document = cast(Mapping[str, Any], load_unique_json(path))
    ports = document["normative_value"]["optimizer_device_ports"]
    result: list[tuple[object, ...]] = list(_STATIC_OPTIMIZER_ROLES)
    for expected in _REGISTERED_PYTHON_OPTIMIZER_ROLES:
        family = expected[0]
        if family not in engines:
            continue
        consumers = [row for row in ports["consumers"] if _arch_engine_id(row) == family]
        rows = [
            row
            for row in ports["enforcement"]["consumer_path_roles"]
            if _arch_engine_id(row) == family
        ]
        if len(consumers) != 1 or len(rows) != 1:
            raise ValueError(f"Python optimizer {family} consumer is absent or duplicated")
        consumer = consumers[0]
        expected_mutations = (
            _PYTHON_IREE_OPTIMIZER_DEVICE_MUTATIONS
            if family == "python_iree"
            else _ALL_OPTIMIZER_DEVICE_MUTATIONS
        )
        if (
            consumer.get("registered_engine_binding") != family
            or consumer.get("source_status")
            != "registered_device_optimizer_source_bound_at_admission"
            or consumer.get("projection_id") != expected[1]
            or tuple(consumer.get("compiler_language_imports", ())) != expected[8]
            or _arch_role(rows[0]) != (*expected[:-1], ())
            or _required_source_mutations(rows[0]) != expected_mutations
        ):
            raise ValueError(f"Python optimizer {family} ARCH identity/selectors differ")
        result.append(expected)
    return tuple(result)
