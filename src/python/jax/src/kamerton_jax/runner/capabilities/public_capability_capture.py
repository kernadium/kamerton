"""Optional own probes; named missing proof never becomes a negative."""

import hashlib
from typing import Any, cast

import rfc8785
from kamerton_python_shared.capability.payloads import (
    CapabilityPayloadCollector,
    CapturedCapabilityEvidence,
)
from kamerton_python_shared.route_selection import RouteIdentity

from ..._internal.capability_runtime import (
    JaxCapabilityObservationOperations,
    JaxProofRuntimeError,
    observe_runtime_device,
    observe_topology_properties,
)
from ...data_type import ElementDataType, TensorView
from ...engine.capability.capability_assessment import (
    CAPABILITY_DTYPES,
    CapabilityStorageWitnessMismatchError,
    ExecutedDTypeObservation,
)
from ...engine.capability.capability_library import observe_executed_library_route
from ...engine.capability.capability_observation import (
    CapabilityTargetNotObservedError,
    observe_capability_target,
)
from ...engine.capability.capability_topology import topology_query_documents
from .._producer_identity import _repository_root, producer_facts
from .capability_evidence import executed_dtype_document
from .prepared_capability_roster import (
    prepare_build_capability_roster,
    prepared_training_residency_rows,
)
from .resident_forward_sequence import resident_forward_sequence_rows


def capture_public_observations(
    anchor: TensorView, admitted_route: RouteIdentity
) -> CapturedCapabilityEvidence:
    """Observe one target; reauthenticate source/device after optional and resident probes."""
    facts = producer_facts()
    producer_bytes = rfc8785.dumps(cast(Any, facts.producer))
    roster = prepare_build_capability_roster(_repository_root())
    operations = JaxCapabilityObservationOperations()
    device = observe_capability_target(anchor, operations)
    payloads = CapabilityPayloadCollector()
    dtype_rows = [_dtype_probe(anchor, dtype, operations, payloads) for dtype in CAPABILITY_DTYPES]
    libraries = [_library_probe(anchor, dtype, operations, payloads) for dtype in CAPABILITY_DTYPES]
    topology = topology_query_documents(observe_topology_properties(anchor))
    resident = resident_forward_sequence_rows(anchor, admitted_route)
    current = producer_facts()
    if (
        observe_runtime_device(anchor) != device
        or rfc8785.dumps(cast(Any, current.producer)) != producer_bytes
        or current.consumed_versions != facts.consumed_versions
    ):
        raise RuntimeError("JAX source or selected device changed during capability observation")
    document_bytes = rfc8785.dumps(
        cast(
            Any,
            {
                "producer": facts.producer,
                "producer_identity_sha256": hashlib.sha256(producer_bytes).hexdigest(),
                **facts.consumed_versions.document(),
                "observations": {
                    "target_identity": {
                        "scheme": device.target_identity_scheme,
                        "value": device.target_identity_value,
                    },
                    "dtype_observations": dtype_rows,
                },
                "library_observations": libraries,
                "topology_queries": list(topology),
                "resident_forward_sequence": resident,
                "prepared_build_roster": {
                    "path": payloads.retain(roster.canonical_bytes),
                    "sha256": roster.sha256,
                    "byte_count": str(len(roster.canonical_bytes)),
                },
                "prepared_training_state_residency": list(prepared_training_residency_rows()),
            },
        )
    )
    return CapturedCapabilityEvidence(document_bytes, payloads.snapshot())


def _dtype_probe(
    anchor: TensorView,
    dtype: ElementDataType,
    operations: JaxCapabilityObservationOperations,
    payloads: CapabilityPayloadCollector,
) -> dict[str, object]:
    try:
        observation = operations.execute_dtype_probe(anchor, dtype)
    except CapabilityStorageWitnessMismatchError as error:
        if error.observation.dtype is not dtype or error.observation.result_dtype is not dtype:
            raise ValueError("failed storage witness crossed its requested dtype") from error
        return {
            **executed_dtype_document(error.observation, payloads),
            "storage_witness_passed": False,
            "expected_output_words": list(error.expected_words),
        }
    except MemoryError, CapabilityTargetNotObservedError:
        raise
    except (OSError, NotImplementedError, JaxProofRuntimeError) as error:
        return {
            "dtype": dtype.value,
            "missing_proof": f"dtype proof missing: {type(error).__name__}: {error}",
        }
    if (
        type(observation) is not ExecutedDTypeObservation
        or observation.dtype is not dtype
        or observation.result_dtype is not dtype
    ):
        raise ValueError("dtype capability probe returned a foreign or crossed typed record")
    return {**executed_dtype_document(observation, payloads), "storage_witness_passed": True}


def _library_probe(
    anchor: TensorView,
    dtype: ElementDataType,
    operations: JaxCapabilityObservationOperations,
    payloads: CapabilityPayloadCollector,
) -> dict[str, object]:
    try:
        observation = operations.execute_matrix_probe(anchor, dtype)
    except MemoryError, CapabilityTargetNotObservedError:
        raise
    except (OSError, NotImplementedError, JaxProofRuntimeError) as error:
        return {
            "dtype": dtype.value,
            "missing_proof": f"executed HLO missing: {type(error).__name__}: {error}",
        }
    if (
        type(observation) is not ExecutedDTypeObservation
        or observation.dtype is not dtype
        or observation.result_dtype is not ElementDataType.FP32
    ):
        raise ValueError("library capability probe returned a foreign or crossed typed record")
    try:
        library = observe_executed_library_route(observation)
    except ValueError as error:
        return {
            "dtype": dtype.value,
            "missing_proof": f"executed HLO targets unclassified: {error}",
        }
    if not library.library_accelerated:
        return {
            "dtype": dtype.value,
            "missing_proof": (
                "no recognized vendor call in executed 2x2 HLO; library non-use unproven"
            ),
            "question_scope": "executed_shape_limited_2x2_probe",
            "executed_program": executed_dtype_document(observation, payloads),
        }
    return {
        "dtype": dtype.value,
        "library_accelerated": library.library_accelerated,
        "vendor_custom_call_targets": list(library.vendor_custom_call_targets),
        "question_scope": "executed_shape_limited_2x2_probe",
        "executed_program": executed_dtype_document(observation, payloads),
    }
