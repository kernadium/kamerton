"""Private producer/device/query/full-roster joins; no public registration.

This source adapter retains actual query outcomes without converting unknown
to false. A complete private query artifact is not the public capabilities
result: nine topology slots and actual producer identity remain mandatory;
unregistered candidate evidence never constitutes catalog admission.
"""

from kamerton_mojo.engine.max_gpu.max_gpu_capability_facts import (
    MaxGpuCapabilityAssessment,
    MaxGpuCapabilityDisposition,
    MaxGpuCapabilityQueryError,
    MaxGpuPredicateObservation,
)
from kamerton_mojo.runner.canonical_json import (
    _append_ascii,
    _append_json_string,
)
from kamerton_mojo.engine.max_gpu.max_gpu_topology_facts import (
    MaxGpuTopologyObservation,
    validate_max_gpu_topology,
)
from kamerton_mojo.runner.graph.graph_snapshot import _json_value
from kamerton_mojo.runner.capability.max_gpu_current_producer import (
    authenticate_actual_max_capability_producer,
    authenticate_actual_max_capability_publication,
    _max_capability_producer_is_selected,
)
from kamerton_mojo.runner.capability.max_gpu_prospective_registration import (
    PrivateMaxGpuProspectivePredicateRegistration,
    private_max_registration_rows,
)
from kamerton_mojo.runner.device.route_selection import (
    PrivateMaxGpuDeviceSelection,
    admit_private_max_gpu_selected_execution,
)
from kamerton_mojo.runner.device.target_tuple import (
    encode_private_max_gpu_target_tuple,
)
from kamerton_mojo.runner.native.native_snapshot_context import (
    _digest,
)
from kamerton_mojo.runner.operation_failure import (
    OperationFailure,
    _unimplemented,
    _usage,
)
from kamerton_mojo.runner.report.report_parsing import _is_nonblank
from kamerton_mojo.runner.request.request_identity import _append_execution
from kamerton_mojo.runner.request.request_semantics import _same_execution
from kamerton_mojo.runner.selftest.selftest_max_gpu_build_inputs import (
    private_max_build_routes,
)
from kamerton_mojo.runner.selftest.selftest_max_gpu_roster import (
    PrivateMaxGpuBuildRoster,
    _max_roster_route_bytes,
)
from kamerton_mojo.runner.snapshot.snapshot_json import (
    array,
    canonical,
    field,
    text,
)
from kamerton_mojo.runner.snapshot.snapshot_producer_identity import (
    MojoSnapshotProducerIdentity,
    admit_mojo_snapshot_producer,
)
from kamerton_mojo.runner.types import (
    RequestedExecution,
    RunnerJsonValue,
)


def _private_max_device_key(
    facts: MaxGpuCapabilityAssessment, tuple_bytes: List[UInt8]
) raises OperationFailure -> RunnerJsonValue:
    if (
        facts.api != "hip"
        or facts.ordinal != 0
        or tuple_bytes
        != encode_private_max_gpu_target_tuple(
            facts.api, facts.ordinal, facts.name
        )
    ):
        raise _usage("max_query_device_identity_mismatch")
    var value: String
    try:
        value = String(from_utf8=tuple_bytes)
    except _:
        raise _usage("max_query_device_identity_mismatch")
    var bytes = List[UInt8]()
    _append_ascii(
        bytes,
        '{"backend_id":"gpu_max","device_id":"hip_gpu0","engine_id":"mojo","provider_id":"project_owned_max","target_identity":{"scheme":"max_device_context_tuple","value":',
    )
    _append_json_string(bytes, value)
    _append_ascii(bytes, "}}")
    return _json_value(bytes)


def _private_max_producer_bytes(
    producer: MojoSnapshotProducerIdentity,
    selected_registration: Bool = False,
) raises OperationFailure -> List[UInt8]:
    var bytes = producer.bytes()
    var value = _json_value(bytes)
    var implementation = field(value, "implementation")
    var registered = field(implementation, "registered").tokens()
    if (
        canonical(value) != bytes
        or text(field(implementation, "family_id")) != "mojo"
        or text(field(implementation, "projection_id")) != "mojo"
        or len(registered) != 1
    ):
        raise _usage("max_query_producer_not_unregistered_candidate")
    var producer_selected = _max_capability_producer_is_selected(producer)
    if selected_registration:
        if not producer_selected:
            raise _unimplemented("max_engine_catalog_registration_unavailable")
        # The current-process producer factory derives registration only from
        # its compiled catalog. A caller-supplied true field supplies no authority.
        _ = authenticate_actual_max_capability_producer(producer)
    elif producer_selected:
        raise _usage("max_query_producer_not_unregistered_candidate")
    return bytes^


def _require_private_max_producer_executable(
    producer_bytes: List[UInt8], executable_sha256: String
) raises OperationFailure:
    # The published producer digest is the running image, as on the CPU route
    # and in the harness binding; the composite stays as detail and must name it.
    try:
        var artifacts = field(_json_value(producer_bytes), "build_artifacts")
        var files = array(field(artifacts, "files"))
        if (
            len(files) == 1
            and text(field(files[0], "sha256")) == executable_sha256
        ):
            return
    except _:
        pass
    raise _usage("max_query_producer_executable_mismatch")


def _private_max_residency_bytes(
    roster: PrivateMaxGpuBuildRoster, routes: List[RequestedExecution]
) raises OperationFailure -> List[UInt8]:
    var expected = private_max_build_routes()
    if (
        len(routes) != 2
        or len(roster.route_sha256s) != 2
        or len(roster.rows) != 8
    ):
        raise _usage("max_query_build_roster_denominator_mismatch")
    for index in range(2):
        if not _same_execution(routes[index], expected[index]):
            raise _usage("max_query_build_roster_denominator_mismatch")
        _ = roster.selected_rows(routes[index])
    return _private_max_residency_metadata_bytes(routes)


def _private_max_route_order(
    routes: List[RequestedExecution],
) raises OperationFailure -> List[Int]:
    var order: List[Int] = [0, 1]
    var shas = List[String]()
    for index in range(2):
        shas.append(_digest(_max_roster_route_bytes(routes[index])))
    if shas[1] < shas[0]:
        order[0] = 1
        order[1] = 0
    return order^


def _encode_ordered_route_records(
    routes: List[RequestedExecution], prefix: String, suffix: String
) raises OperationFailure -> List[UInt8]:
    var order = _private_max_route_order(routes)
    var bytes = List[UInt8]()
    _append_ascii(bytes, "[")
    for ordinal in range(2):
        if ordinal != 0:
            _append_ascii(bytes, ",")
        _append_ascii(bytes, prefix)
        _append_execution(bytes, routes[order[ordinal]])
        _append_ascii(bytes, suffix)
    _append_ascii(bytes, "]")
    return bytes^


def _private_max_residency_metadata_bytes(
    routes: List[RequestedExecution],
) raises OperationFailure -> List[UInt8]:
    return _encode_ordered_route_records(
        routes, '{"resolved_execution":', ',"status":"implemented"}'
    )


def _private_max_repeatability_bytes(
    residency_bytes: List[UInt8],
) raises OperationFailure -> List[UInt8]:
    # Capture the closed build denominator once. No device fact is a replay
    # assessment, and no caller-supplied assessment is defaulted or normalized.
    var routes = private_max_build_routes()
    if residency_bytes != _private_max_residency_metadata_bytes(routes):
        raise _usage("max_query_build_roster_denominator_mismatch")
    return _encode_ordered_route_records(
        routes,
        '{"declaration":"repeatable","resolved_execution":',
        ',"status":"not_assessed"}',
    )


def _require_private_max_query_argv(argv: List[String]) raises OperationFailure:
    if (
        len(argv) != 6
        or argv[1] != "capabilities"
        or argv[2] != "--request"
        or argv[4] != "--report"
    ):
        raise _usage("max_query_actual_process_argv_required")
    for argument in argv:
        if argument.byte_length() == 0:
            raise _usage("max_query_actual_process_argv_required")
        for byte in argument.as_bytes():
            if byte == 0:
                raise _usage("max_query_actual_process_argv_required")


@fieldwise_init
struct PrivateMaxGpuBoundRuntimeQuery(ImplicitlyCopyable):
    var registration: PrivateMaxGpuProspectivePredicateRegistration
    var observation: MaxGpuPredicateObservation

    def missing_proof(self) raises OperationFailure -> String:
        if Bool(self.value()) or not _is_nonblank(
            self.observation.detail_identifier
        ):
            raise _usage("max_not_claimed_missing_proof_invalid")
        return self.observation.detail_identifier

    def value(self) raises OperationFailure -> Optional[Bool]:
        try:
            self.observation.validate()
        except _:
            raise _usage("max_query_observation_invalid")
        if (
            not self.registration.dtype
            or self.observation.dtype != self.registration.dtype.value()
            or self.observation.predicate_kind != self.registration.kind
        ):
            raise _usage("max_query_predicate_registration_mismatch")
        _ = self.registration.canonical_row()
        if self.observation.disposition == MaxGpuCapabilityDisposition.unknown:
            return Optional[Bool]()
        try:
            return Optional(self.observation.disposition.value())
        except _:
            raise _usage("max_query_observation_invalid")


def _require_retained_query_observation(
    query: PrivateMaxGpuBoundRuntimeQuery, facts: MaxGpuCapabilityAssessment
) raises OperationFailure:
    var found = False
    for fact_index in range(9):
        ref fact = facts.predicates[fact_index]
        ref bound = query.observation
        if (
            fact.dtype == bound.dtype
            and fact.predicate_kind == bound.predicate_kind
            and fact.disposition == bound.disposition
            and fact.query_identifier == bound.query_identifier
            and fact.detail_identifier == bound.detail_identifier
        ):
            found = True
    if not found:
        raise _usage("max_query_retained_observation_changed")
    if not query.value():
        _ = query.missing_proof()


@fieldwise_init
struct PrivateMaxGpuQueryBinding(Movable):
    var facts: MaxGpuCapabilityAssessment
    var topology: List[MaxGpuTopologyObservation]
    var device_key: RunnerJsonValue
    var producer_bytes: List[UInt8]
    var producer_sha256: String
    var producer_argv: List[String]
    var queries: List[PrivateMaxGpuBoundRuntimeQuery]
    var target_registration: PrivateMaxGpuProspectivePredicateRegistration
    var full_roster_bytes: List[UInt8]
    var full_roster_sha256: String
    var training_state_residency_bytes: List[UInt8]
    var selected_registration: Bool

    def require_complete_observations(self) raises OperationFailure:
        _ = _private_max_producer_bytes(
            admit_mojo_snapshot_producer(_json_value(self.producer_bytes)),
            self.selected_registration,
        )
        try:
            self.facts.validate()
        except error:
            if error == MaxGpuCapabilityQueryError.observation_unavailable:
                raise _unimplemented(
                    "max_mandatory_capability_observation_unavailable"
                )
            raise _usage("max_query_observation_invalid")
        _require_private_max_producer_executable(
            self.producer_bytes, self.producer_sha256
        )
        if (
            _digest(self.full_roster_bytes) != self.full_roster_sha256
            or len(self.queries) != 6
        ):
            raise _usage("max_query_retained_binding_changed")
        var tuple_bytes = encode_private_max_gpu_target_tuple(
            self.facts.api, self.facts.ordinal, self.facts.name
        )
        if canonical(self.device_key) != canonical(
            _private_max_device_key(self.facts, tuple_bytes)
        ):
            raise _usage("max_query_retained_device_key_changed")
        var registrations = private_max_registration_rows()
        for index in range(6):
            ref query = self.queries[index]
            if (
                canonical(query.registration.canonical_row())
                != canonical(registrations[index].canonical_row())
                or query.registration.query_id != registrations[index].query_id
            ):
                raise _usage("max_query_predicate_registration_mismatch")
            _require_retained_query_observation(query, self.facts)
        if (
            canonical(self.target_registration.canonical_row())
            != canonical(registrations[6].canonical_row())
            or self.target_registration.query_id != registrations[6].query_id
        ):
            raise _usage("max_query_target_registration_mismatch")
        _require_private_max_query_argv(self.producer_argv)
        _ = _private_max_repeatability_bytes(
            self.training_state_residency_bytes
        )

    def require_public_capabilities(self) raises OperationFailure:
        self.require_complete_observations()
        authenticate_actual_max_capability_publication(
            admit_mojo_snapshot_producer(_json_value(self.producer_bytes)),
            self.selected_registration,
        )
        try:
            validate_max_gpu_topology(self.topology, True)
        except _:
            raise _unimplemented(
                "max_mandatory_topology_observation_unavailable"
            )


def bind_private_max_gpu_query(
    facts: MaxGpuCapabilityAssessment,
    topology: List[MaxGpuTopologyObservation],
    tuple_bytes: List[UInt8],
    route: RequestedExecution,
    selection: PrivateMaxGpuDeviceSelection,
    producer: MojoSnapshotProducerIdentity,
    executable_sha256: String,
    argv: List[String],
    roster: PrivateMaxGpuBuildRoster,
    build_routes: List[RequestedExecution],
    selected_registration: Bool = False,
) raises OperationFailure -> PrivateMaxGpuQueryBinding:
    try:
        facts.validate()
        validate_max_gpu_topology(topology, False)
    except _:
        raise _usage("max_query_observation_invalid")
    admit_private_max_gpu_selected_execution(route, selection)
    if facts.api != selection.native_api or facts.ordinal != Int64(
        selection.native_ordinal
    ):
        raise _usage("max_query_selected_owner_changed")
    _ = roster.selected_rows(route)
    var residency = _private_max_residency_bytes(roster, build_routes)
    _require_private_max_query_argv(argv)
    var key = _private_max_device_key(facts, tuple_bytes)
    var producer_bytes = _private_max_producer_bytes(
        producer, selected_registration
    )
    _require_private_max_producer_executable(producer_bytes, executable_sha256)
    var registrations = private_max_registration_rows()
    var queries = List[PrivateMaxGpuBoundRuntimeQuery]()
    for row_index in range(6):
        var registration = registrations[row_index]
        var found = -1
        for fact_index in range(9):
            ref observation = facts.predicates[fact_index]
            if (
                observation.dtype == registration.dtype.value()
                and observation.predicate_kind == registration.kind
            ):
                found = fact_index
        if found == -1:
            raise _usage("max_query_predicate_registration_mismatch")
        queries.append(
            PrivateMaxGpuBoundRuntimeQuery(
                registration, facts.predicates[found]
            )
        )
    return PrivateMaxGpuQueryBinding(
        facts.copy(),
        topology.copy(),
        key^,
        producer_bytes^,
        executable_sha256,
        argv.copy(),
        queries^,
        registrations[6],
        roster.bytes.copy(),
        roster.sha256,
        residency^,
        selected_registration,
    )
