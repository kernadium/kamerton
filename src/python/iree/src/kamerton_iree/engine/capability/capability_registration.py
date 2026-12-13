"""Exact private python_iree predicate registration proposals; not an installed roster."""

from dataclasses import dataclass
from typing import Literal

from ...kernels.execution_target import HIP_TARGET, LOCAL_TASK_TARGET

type CapabilityDtype = Literal["bf16", "fp16", "fp32"]
type DtypePredicateKind = Literal[
    "type_present", "library_accelerated", "native_matrix_core_on_this_device"
]
type PredicateKind = DtypePredicateKind | Literal["target_identity_observed"]
type EvaluationClassification = Literal["compile_target", "runtime_query"]

PROPOSED_PROVIDER_ROUTE_ID = HIP_TARGET.provider_route_id
# The CPU route's own registrations: same dtypes and kinds, named after the local-task route.
CPU_PROVIDER_ROUTE_ID = LOCAL_TASK_TARGET.provider_route_id
# FP16 remains recognized for converters/history, not required answers.
DTYPE_DENOMINATOR: tuple[CapabilityDtype, ...] = ("bf16", "fp32")
PREDICATE_KINDS: tuple[DtypePredicateKind, ...] = (
    "library_accelerated",
    "native_matrix_core_on_this_device",
    "type_present",
)


@dataclass(frozen=True, slots=True)
class PredicateRegistrationProposal:
    """Exactly the six operative registration fields, with no activation marker.

    Dtype predicates name their dtype; the route's target-identity predicate has none.
    """

    provider_route_id: str
    dtype: CapabilityDtype | None
    predicate_kind: PredicateKind
    predicate_id: str
    evaluation_classification: EvaluationClassification
    unsupported_reason_code: str


def _registration(
    dtype: CapabilityDtype, kind: DtypePredicateKind, route_id: str = PROPOSED_PROVIDER_ROUTE_ID
) -> PredicateRegistrationProposal:
    reasons = {
        "type_present": "dtype_not_present",
        "library_accelerated": "library_acceleration_not_supported",
        "native_matrix_core_on_this_device": "native_matrix_core_not_supported_on_this_device",
    }
    return PredicateRegistrationProposal(
        provider_route_id=route_id,
        dtype=dtype,
        predicate_kind=kind,
        predicate_id=f"{route_id}.{dtype}.{kind}",
        evaluation_classification="runtime_query"
        if kind == "library_accelerated"
        else "compile_target",
        unsupported_reason_code=reasons[kind],
    )


def target_identity_registration(route_id: str) -> PredicateRegistrationProposal:
    """PROTOCOL-001's target-identity predicate of one route: its HAL query found its device."""
    return PredicateRegistrationProposal(
        provider_route_id=route_id,
        dtype=None,
        predicate_kind="target_identity_observed",
        predicate_id=f"{route_id}.target_identity_observed",
        evaluation_classification="runtime_query",
        unsupported_reason_code="target_identity_not_observed",
    )


def _route_registrations(route_id: str) -> tuple[PredicateRegistrationProposal, ...]:
    """One route's six dtype predicates, then its target-identity predicate."""
    return (
        *(
            _registration(dtype, kind, route_id)
            for dtype in DTYPE_DENOMINATOR
            for kind in PREDICATE_KINDS
        ),
        target_identity_registration(route_id),
    )


PRIVATE_PREDICATE_REGISTRATIONS = _route_registrations(PROPOSED_PROVIDER_ROUTE_ID)
CPU_PREDICATE_REGISTRATIONS = _route_registrations(CPU_PROVIDER_ROUTE_ID)
# Each registered route's own seven predicate registrations, GPU route first.
ROUTE_PREDICATE_REGISTRATIONS = {
    PROPOSED_PROVIDER_ROUTE_ID: PRIVATE_PREDICATE_REGISTRATIONS,
    CPU_PROVIDER_ROUTE_ID: CPU_PREDICATE_REGISTRATIONS,
}
