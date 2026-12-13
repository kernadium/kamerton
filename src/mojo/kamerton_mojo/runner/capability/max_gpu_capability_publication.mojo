"""Actual MAX capability publication ports, never incomplete snapshots.

Current-image producer authentication precedes this assembly. Candidate review
evidence does not admit a catalog row. Missing real
predicates or topology remain typed unimplemented; no default fact is supplied.
"""

from kamerton_mojo.runner.dispatch.dispatch_types import RunnerOutputPayload
from kamerton_mojo.runner.capability.max_gpu_capability_authority import (
    PrivateMaxGpuCapabilityAuthority,
)
from kamerton_mojo.runner.capability.max_gpu_capabilities_result import (
    encode_private_max_capabilities_result,
)
from kamerton_mojo.runner.capability.max_gpu_query_binding import (
    PrivateMaxGpuQueryBinding,
)
from kamerton_mojo.runner.capability.max_gpu_topology_evidence import (
    encode_private_max_gpu_complete_evidence,
)
from kamerton_mojo.runner.native.native_publication import (
    PreparedCapabilityPublication,
    _admit_capability_evidence_declaration,
    _capability_evidence_artifact,
)
from kamerton_mojo.runner.operation_failure import OperationFailure
from kamerton_mojo.runner.graph.graph_snapshot import _json_value
from kamerton_mojo.runner.types import (
    EngineRequest,
    RunnerJsonValue,
)


comptime PreparedMaxCapabilities = PreparedCapabilityPublication[
    PrivateMaxGpuCapabilityAuthority
]


def prepare_max_capability_publication(
    request: EngineRequest, var binding: PrivateMaxGpuQueryBinding
) raises OperationFailure -> PreparedMaxCapabilities:
    binding.require_public_capabilities()
    var declaration = _admit_capability_evidence_declaration(
        request, "max_capabilities_output_set_invalid"
    )
    var bytes = encode_private_max_gpu_complete_evidence(binding)
    var artifact = _capability_evidence_artifact(declaration, bytes)
    var result = _json_value(
        encode_private_max_capabilities_result(binding, artifact, bytes)
    )
    var output = RunnerOutputPayload(declaration, bytes.copy())
    var authority = PrivateMaxGpuCapabilityAuthority(binding^, artifact, bytes^)
    return PreparedMaxCapabilities(authority^, output^, result^)
