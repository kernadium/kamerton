"""Runtime request and record contracts for the verdict-free numerics configuration study."""

import re
from typing import Final, NamedTuple

CONTROL_VARIABLES: Final = (
    "OPENBLAS_NUM_THREADS",
    "OPENBLAS_CORETYPE",
    "NPY_DISABLE_CPU_FEATURES",
    "GLIBC_TUNABLES",
    "ATEN_CPU_CAPABILITY",
    "DNNL_MAX_CPU_ISA",
    "OPENBLAS_L2_SIZE",
)


class NumericsRuntimeError(RuntimeError):
    """Refuse an untrusted or unresolved numerical runtime configuration."""


class RuntimeRequest(NamedTuple):
    provider: str
    version: str
    build_configuration: str
    openblas_num_threads: int
    openblas_coretype: str
    numpy_disable_cpu_features: str | None = None
    glibc_tunables: str | None = None
    aten_cpu_capability: str | None = None
    dnnl_max_cpu_isa: str | None = None
    openblas_l2_size: str | None = None


_UNSUPPORTED_MECHANISMS: Final = re.findall(
    r"[a-z0-9_]+",
    "atomics autotuning dtype fma_contraction partitioning vendor_algorithm "
    "cross_microarchitecture_bit_identity",
)


_MODE_MATRIX_ROWS: Final = (
    "simd_basic_ops=accuracy_neutral_not_tested",
    "simd_reductions=repeatability_only_attested",
    "float64_exp_log_dispatch=accuracy_and_repeatability_attested",
    "fma_contraction=orthogonal_explicit_mode_unresolved",
)


_SENSITIVITY_HYPOTHESES: Final = (
    "OPENBLAS_NUM_THREADS may change the block up/gate/down GEMMs above the build threshold; "
    "the below-threshold case may remain equal, and a pool limit does not prove thread use.",
    "NPY_DISABLE_CPU_FEATURES may change float64 add-reduction, exp, and log dispatch. Reduction "
    "variation tests repeatability; float64 exp/log dispatch is also accuracy-relevant.",
    "OPENBLAS_CORETYPE and GLIBC_TUNABLES may change kernel or libm routes; flags alone do not "
    "warrant cross-microarchitecture bit identity.",
    "FMA contraction is orthogonal to SIMD, is not isolated by this matrix, and remains a separate "
    "explicit unresolved mode row.",
    "ATEN_CPU_CAPABILITY and DNNL_MAX_CPU_ISA should not affect this NumPy-only worker because "
    "their consumers are deliberately not loaded.",
)


_RECORD_FIELDS: Final = frozenset(
    re.findall(
        r"[a-z0-9_]+",
        "configuration_identity_sha256 input_identity_sha256 mode_matrix_rows numerics_id "
        "phase_digests requested_environment requested_openblas runtime_attestation schema "
        "sensitivity_hypotheses source study_id unsupported_mechanisms",
    )
)
