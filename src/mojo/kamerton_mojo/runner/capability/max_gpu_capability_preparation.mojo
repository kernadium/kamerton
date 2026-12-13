"""Private mojo prospective predicate binding over actual engine query facts.

The exact row IDs remain unselected until the complete MAX registration stamp.
Unknown dtype proofs remain not_claimed, never a boolean or false refusal.
"""

from kamerton_mojo.engine.max_gpu.max_gpu_capability_facts import (
    MaxGpuCapabilityAssessment,
    MaxGpuCapabilityQueryError,
    MaxGpuPredicateObservation,
)
from kamerton_mojo.engine.max_gpu.max_gpu_capability_query import (
    MaxGpuCapabilityProvider,
)
from kamerton_mojo.engine.max_gpu.max_gpu_topology_facts import (
    MaxGpuTopologyObservation,
)
from kamerton_mojo.runner.dispatch.dispatch_types import (
    DispatchRoute,
    RunnerInputPayload,
)
from kamerton_mojo.runner.device.visibility_mapping import (
    PrivateMaxGpuVisibilityMapping,
    require_current_private_max_gpu_visibility,
)
from kamerton_mojo.runner.device.target_tuple import (
    encode_private_max_gpu_target_tuple,
)
from kamerton_mojo.runner.capability.max_gpu_link_evidence import (
    MaxGpuActualLinkClosure,
    capture_max_gpu_link_closure,
)
from kamerton_mojo.runner.capability.max_gpu_compiled_non_use import (
    MaxGpuCompiledNonUseEvidence,
    capture_max_gpu_compiled_non_use,
    bind_max_gpu_compiled_non_use,
)
from kamerton_mojo.runner.capability.max_gpu_prospective_registration import (
    private_max_registration,
    private_max_false_reason,
)
from kamerton_mojo.runner.operation_failure import (
    OperationFailure,
    _unimplemented,
    _usage,
)
from kamerton_mojo.runner.request.request_identity import (
    _authenticate_request_identity,
)
from kamerton_mojo.runner.request.request_semantics import (
    _admit_dispatch_semantics,
)
from kamerton_mojo.runner.types import EngineRequest


def _private_max_predicate_binding(
    observation: MaxGpuPredicateObservation,
) raises OperationFailure -> String:
    try:
        observation.validate()
    except _:
        raise _usage("max_capability_observation_invalid")
    return private_max_registration(
        Optional(observation.dtype), observation.predicate_kind
    ).predicate_id


def _private_max_unsupported_reason(
    kind: String,
) raises OperationFailure -> String:
    return private_max_false_reason(kind)


@fieldwise_init
struct PrivateMaxGpuCapabilityAssessment(Movable):
    var facts: MaxGpuCapabilityAssessment
    var topology: List[MaxGpuTopologyObservation]
    var target_tuple_bytes: List[UInt8]
    var predicate_ids: List[String]
    var link_closure: MaxGpuActualLinkClosure
    var compiled_non_use: MaxGpuCompiledNonUseEvidence

    def require_complete(self) raises OperationFailure:
        try:
            self.facts.validate()
        except error:
            if error == MaxGpuCapabilityQueryError.observation_unavailable:
                raise _unimplemented(
                    "max_mandatory_capability_observation_unavailable"
                )
            raise _usage("max_capability_bindings_invalid")
        if len(
            self.predicate_ids
        ) != 6 or self.target_tuple_bytes != encode_private_max_gpu_target_tuple(
            self.facts.api, self.facts.ordinal, self.facts.name
        ):
            raise _usage("max_capability_bindings_invalid")
        var positions: List[Int] = [0, 1, 2, 6, 7, 8]
        for index in range(6):
            if self.predicate_ids[index] != _private_max_predicate_binding(
                self.facts.predicates[positions[index]]
            ):
                raise _usage("max_capability_bindings_invalid")


def query_private_mapped_max_gpu_capabilities(
    request: EngineRequest,
    inputs: List[RunnerInputPayload],
    mapping: PrivateMaxGpuVisibilityMapping,
) raises OperationFailure -> PrivateMaxGpuCapabilityAssessment:
    """Return typed private evidence only; never publish a partial snapshot."""
    var route: DispatchRoute
    try:
        _ = _authenticate_request_identity(request)
        route = _admit_dispatch_semantics(request, inputs)
    except error:
        raise OperationFailure(error.exit_code(), False, error.identifier())
    if route != DispatchRoute.capabilities:
        raise _usage("max_capabilities_verb_required")
    require_current_private_max_gpu_visibility(mapping, request)
    var facts: MaxGpuCapabilityAssessment
    var topology: List[MaxGpuTopologyObservation]
    try:
        var selected = MaxGpuCapabilityProvider(
            mapping.selection.native_ordinal, mapping.selection.native_api
        ).query_selected_device()
        facts = selected.facts.copy()
        topology = selected.topology.copy()
    except _:
        raise _unimplemented("max_capability_selected_owner_unavailable")
    # The mandatory storage operations have now executed on this exact owner;
    # context identity alone was not used to construct any dtype predicate.
    require_current_private_max_gpu_visibility(mapping, request)
    var tuple_bytes = encode_private_max_gpu_target_tuple(
        facts.api, facts.ordinal, facts.name
    )
    # Current-PID code/mapped-file observations after the actual owned queries.
    # This capture alone releases no negative predicate: qualification must
    # still match consumed code, imports, runtime files and this same owner.
    var link_closure = capture_max_gpu_link_closure()
    var compiled_non_use = capture_max_gpu_compiled_non_use(link_closure)
    bind_max_gpu_compiled_non_use(facts, compiled_non_use)
    var ids = List[String]()
    for index in range(len(facts.predicates)):
        if facts.predicates[index].dtype != "fp16":
            ids.append(_private_max_predicate_binding(facts.predicates[index]))
    return PrivateMaxGpuCapabilityAssessment(
        facts^, topology^, tuple_bytes^, ids^, link_closure^, compiled_non_use^
    )
