"""Immutable per-route capability evidence contracts and strict-scalar witness rosters."""

from __future__ import annotations

from dataclasses import dataclass

CAPABILITY_DTYPES = ("bf16", "fp32")
DTYPE_PREDICATE_KINDS = ("type_present", "library_accelerated", "native_matrix_core_on_this_device")

STRICT_SCALAR_V1_WITNESS_IDS: frozenset[str] = frozenset(
    {
        "binary64_operation_store",
        "binary32_operation_store",
        "plain_multiply_add_binary64",
        "explicit_fused_multiply_add_binary64",
        "plain_square_sum_binary32",
        "explicit_fused_square_sum_binary32",
        "round_to_nearest_even_lower",
        "round_to_nearest_even_upper",
        "divide_one_third",
        "divide_minimum_subnormal_tie_to_zero",
        "divide_minimum_subnormal_tie_to_even",
        "square_root_minimum_subnormal",
        "square_root_below_one",
        "log_minimum_subnormal",
        "log_maximum_subnormal",
        "log_minimum_normal",
        "log_minimum_normal_successor",
        "log_one_half",
        "log_inverse_square_root_two",
        "log_one_predecessor",
        "log_one",
        "log_one_successor",
        "log_two",
        "log_ten_successor",
        "log_maximum_finite",
    }
)
JULIA_STRICT_SCALAR_WITNESS_IDS: frozenset[str] = frozenset(
    {
        "environment",
        *(f"log32.{index}" for index in range(19)),
        *(f"div32.{index}" for index in range(10)),
        *(f"sqrt32.{index}" for index in range(17)),
    }
)
STRICT_SCALAR_ROSTERS: dict[str, frozenset[str]] = {
    "strict_scalar_semantics_battery_v1": STRICT_SCALAR_V1_WITNESS_IDS,
    "julia-strict-scalar-v1": JULIA_STRICT_SCALAR_WITNESS_IDS,
}
KOKKOS_ROUTE_PREDICATES: frozenset[str] = frozenset(
    {
        "cpp_kokkos_kokkos_hip_bf16_route_available",
        "cpp_kokkos_kokkos_hip_fp32_route_available",
    }
)


@dataclass(frozen=True, slots=True)
class RouteEvidenceContract:
    """Expected schema, assessment-hash mode, battery revision and extra predicates per route."""

    schema: str | None
    assessment: str
    battery_revision: str | None = None
    extra_predicate_ids: frozenset[str] = frozenset()


ROUTE_CONTRACTS: dict[tuple[str, str], RouteEvidenceContract] = {
    ("cpp_hip", "rocm_hip"): RouteEvidenceContract(
        "kamerton.cpp_hip_capability_evidence/v1", "self_hash"
    ),
    ("cpp_kokkos", "kokkos_hip"): RouteEvidenceContract(
        None,
        "strict_scalar",
        "strict_scalar_semantics_battery_v1",
        KOKKOS_ROUTE_PREDICATES,
    ),
    ("julia", "cpu_blas"): RouteEvidenceContract(
        "kamerton.julia_capability_evidence/v1", "julia_host", "julia-strict-scalar-v1"
    ),
    ("julia", "reactant_xla"): RouteEvidenceContract(
        "kamerton.julia_reactant_capability_evidence/v1",
        "self_hash",
        "julia-strict-scalar-v1",
    ),
    ("mojo", "cpu_scalar"): RouteEvidenceContract(None, "none"),
    ("mojo", "gpu_max"): RouteEvidenceContract("kamerton.mojo_max_query/v1", "none"),
    ("python_iree", "llvm_cpu"): RouteEvidenceContract(None, "self_hash"),
    ("python_iree", "rocm_hip"): RouteEvidenceContract(None, "self_hash"),
    ("python_jax", "cpu_jax"): RouteEvidenceContract(None, "self_hash"),
    ("python_jax", "gpu_jax"): RouteEvidenceContract(None, "self_hash"),
    ("python_pytorch", "pytorch"): RouteEvidenceContract(
        "kamerton.python_pytorch_capability_evidence/v1", "self_hash"
    ),
    ("python_triton", "gpu_triton"): RouteEvidenceContract(
        "kamerton.python_triton_capability_evidence/v1", "self_hash"
    ),
    ("rust_burn", "burn_flex"): RouteEvidenceContract(
        "kamerton.burn_capability_evidence/v1", "none"
    ),
    ("rust_burn", "burn_rocm"): RouteEvidenceContract(
        "kamerton.burn_capability_evidence/v1", "none"
    ),
    ("rust_cubecl", "cubecl_hip"): RouteEvidenceContract(
        "kamerton.rust_cubecl_capability_evidence/v1",
        "strict_scalar",
        "strict_scalar_semantics_battery_v1",
    ),
    ("rust_educational", "cpu_scalar"): RouteEvidenceContract(
        "kamerton.rust_capability_evidence/v1",
        "strict_scalar",
        "strict_scalar_semantics_battery_v1",
    ),
    ("rust_optimized", "cpu_native"): RouteEvidenceContract(
        "kamerton.rust_optimized_capability_evidence/v1", "none"
    ),
}

__all__ = [
    "JULIA_STRICT_SCALAR_WITNESS_IDS",
    "KOKKOS_ROUTE_PREDICATES",
    "ROUTE_CONTRACTS",
    "STRICT_SCALAR_ROSTERS",
    "STRICT_SCALAR_V1_WITNESS_IDS",
    "RouteEvidenceContract",
]
