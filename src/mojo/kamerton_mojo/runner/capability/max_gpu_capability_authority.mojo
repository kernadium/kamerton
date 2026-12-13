"""Private exact assessment authority; not a selected engine-catalog admission.

The existing report validator consumes this interface without a permissive
fixture bypass. Public binding still requires stamped catalog/producer identity
and actual retained-file publication, neither supplied by this private type.
"""

from kamerton_mojo.runner.dispatch.dispatch_types import (
    RunnerCapabilityAuthority,
)
from kamerton_mojo.runner.errors import RunnerDispatchError
from kamerton_mojo.runner.capability.max_gpu_capabilities_result import (
    encode_private_max_capabilities_result,
)
from kamerton_mojo.runner.capability.max_gpu_query_binding import (
    PrivateMaxGpuQueryBinding,
)
from kamerton_mojo.runner.request.request_semantics import (
    _same_execution,
    _same_reference,
)
from kamerton_mojo.runner.selftest.selftest_max_gpu_build_inputs import (
    private_max_build_routes,
)
from kamerton_mojo.runner.snapshot.snapshot_json import canonical
from kamerton_mojo.runner.types import (
    ArtifactReference,
    RequestedExecution,
    RunnerJsonValue,
)


@fieldwise_init
struct PrivateMaxGpuCapabilityAuthority(Movable, RunnerCapabilityAuthority):
    var binding: PrivateMaxGpuQueryBinding
    var evidence: ArtifactReference
    var retained_bytes: List[UInt8]

    def _require_route(
        self, route: RequestedExecution
    ) raises RunnerDispatchError:
        var found = False
        for candidate in private_max_build_routes():
            found = found or _same_execution(route, candidate)
        if not found:
            raise RunnerDispatchError.invalid_result

    def authenticate_capabilities(
        self,
        requested_execution: RequestedExecution,
        capability_evidence: ArtifactReference,
        capabilities: RunnerJsonValue,
    ) raises RunnerDispatchError:
        self._require_route(requested_execution)
        if not _same_reference(capability_evidence, self.evidence):
            raise RunnerDispatchError.invalid_result
        var matches: Bool
        try:
            var expected = encode_private_max_capabilities_result(
                self.binding, self.evidence, self.retained_bytes
            )
            matches = canonical(capabilities) == expected
        except _:
            raise RunnerDispatchError.invalid_result
        if not matches:
            raise RunnerDispatchError.invalid_result

    def authenticate_refusal(
        self,
        requested_execution: RequestedExecution,
        reason_code: String,
        capability_predicate_id: String,
        predicate_value: Bool,
    ) raises RunnerDispatchError:
        self._require_route(requested_execution)
        if predicate_value:
            raise RunnerDispatchError.invalid_result
        try:
            # Reverify complete observations and the entire artifact before a
            # retained false fact is allowed to govern the ordinary exit-5 row.
            _ = encode_private_max_capabilities_result(
                self.binding, self.evidence, self.retained_bytes
            )
            for index in range(6):
                ref query = self.binding.queries[index]
                if (
                    query.registration.predicate_id == capability_predicate_id
                    and query.registration.unsupported_reason == reason_code
                    and query.registration.dtype.value()
                    == requested_execution.compute_dtype()
                ):
                    var observed = query.value()
                    if Bool(observed) and not observed.value():
                        return
        except _:
            raise RunnerDispatchError.invalid_result
        raise RunnerDispatchError.invalid_result
