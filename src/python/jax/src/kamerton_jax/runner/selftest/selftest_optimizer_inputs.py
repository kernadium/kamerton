"""Original retained selftest optimizer inputs authenticated before JAX device work."""

import hashlib
from dataclasses import asdict, dataclass, replace
from functools import partial

from kamerton_canonical.configuration import ExecutionConfiguration
from kamerton_canonical.optimizer.state_persistence.state_artifact import (
    OptimizerStateArtifact,
    PayloadIdentity,
)
from kamerton_canonical.runner.protocol.protocol_records import decode_freeze_selection_json
from kamerton_canonical.runner.protocol.request_records import RequestArtifactReference
from kamerton_python_shared.optimizer.checkpoint.records import OptimizerStateArtifactPayloads
from kamerton_python_shared.runner.artifact_formats import TENSORPACK_FORMAT
from kamerton_python_shared.selftest.optimizer_sources import (
    require_optimizer_apply,
    retained_optimizer_payloads,
)
from kamerton_python_shared.training.state_records import (
    StateMemberReaders,
    decode_state_members,
)

from kamerton_jax.configuration import (
    ConfigurationRecord,
    parse_configuration,
    validate_configuration,
)
from kamerton_jax.engine._configuration import reauthenticate_configuration
from kamerton_jax.engine.parameters.graph_parameters import authenticate_graph_parameters
from kamerton_jax.engine.parameters.state import EngineStateArtifact
from kamerton_jax.optimizer.freeze import FreezeSelection
from kamerton_jax.optimizer.state_identity import (
    OptimizerStateIdentity,
    require_compatible_identity,
    state_identity,
)
from kamerton_jax.tensorpack import TensorRecord

from .._ordinary_admission import ORDINARY_BUDGET
from .._ordinary_errors import invalid
from .._state_inputs import _state_records
from ..training._apply_gradient import _gradient_records
from .selftest_fixtures import BuildSelftestFixtures


@dataclass(frozen=True, slots=True)
class PreparedOptimizerSelftest:
    """Private retained-case authority; not a public gradient-producer admission."""

    configuration: ConfigurationRecord
    parameters: bytes
    parameter_identity: EngineStateArtifact
    state: OptimizerStateArtifactPayloads
    descriptor_identity: PayloadIdentity
    gradients: tuple[TensorRecord, ...]
    batch_identity: str
    freeze_selection: FreezeSelection


def require_optimizer_identity(
    configuration: ConfigurationRecord, descriptor: OptimizerStateArtifact
) -> None:
    require_compatible_identity(
        OptimizerStateIdentity(
            descriptor.configuration_sha256, descriptor.optimizer_state_compatibility
        ),
        state_identity(configuration),
    )


def retained_parameter_identity(
    configuration: ConfigurationRecord, payload: bytes, generation: str
) -> EngineStateArtifact:
    """Authenticate actual bytes/fingerprint separately from the preserved descriptor epoch."""
    artifact = authenticate_graph_parameters(
        configuration, payload, hashlib.sha256(payload).hexdigest(), ORDINARY_BUDGET
    )
    return replace(artifact, parameter_generation_id=generation)


def prepare_optimizer_selftest(
    fixtures: BuildSelftestFixtures, roster_id: str, apply_index: int
) -> PreparedOptimizerSelftest:
    prefix = require_optimizer_apply(roster_id, apply_index)
    case = fixtures.case(roster_id, fixtures.execution.compute_dtype)
    payload = fixtures.case_artifact(case, "configuration")
    original = validate_configuration(
        parse_configuration(
            payload,
            expected_byte_count=len(payload),
            expected_sha256=hashlib.sha256(payload).hexdigest(),
        )
    )
    configuration, _digest = reauthenticate_configuration(
        replace(
            original, execution_configuration=ExecutionConfiguration(**asdict(fixtures.execution))
        )
    )
    state, descriptor_identity = retained_optimizer_payloads(fixtures, case, prefix + "_starting")
    payloads = {
        "optimizer_state": state.descriptor_bytes,
        "optimizer_state_tensorpack": state.state_tensorpack_bytes,
        "neuron_reset_ledger": state.neuron_reset_generation_ledger_bytes,
        "initialization_record": fixtures.case_artifact(case, "initialization_record"),
    }
    references = {
        name: RequestArtifactReference(
            name=name,
            contract_id=TENSORPACK_FORMAT[0],
            media_type=TENSORPACK_FORMAT[1],
            path=name + ".bin",
            byte_count=str(len(value)),
            sha256=hashlib.sha256(value).hexdigest(),
        )
        for name, value in payloads.items()
    }
    members = decode_state_members(
        configuration,
        references,
        payloads,
        StateMemberReaders(
            partial(require_optimizer_identity, configuration),
            partial(_state_records, configuration),
            invalid,
        ),
    )
    parameters = fixtures.case_artifact(case, prefix + "_starting_parameters")
    parameter_identity = retained_parameter_identity(
        configuration, parameters, members.descriptor.parameter_generation_id
    )
    gradient_payload = fixtures.case_artifact(case, prefix + "_expected_gradient_snapshot")
    gradient_reference = RequestArtifactReference(
        name="gradient_snapshot",
        contract_id=TENSORPACK_FORMAT[0],
        media_type=TENSORPACK_FORMAT[1],
        path="gradient.tensorpack",
        byte_count=str(len(gradient_payload)),
        sha256=hashlib.sha256(gradient_payload).hexdigest(),
    )
    freeze_payload = fixtures.case_artifact(case, prefix + "_freeze_selection")
    freeze = decode_freeze_selection_json(
        configuration.model_configuration,
        freeze_payload,
        expected_byte_count=len(freeze_payload),
        expected_sha256=hashlib.sha256(freeze_payload).hexdigest(),
    )
    return PreparedOptimizerSelftest(
        configuration,
        parameters,
        parameter_identity,
        state,
        descriptor_identity,
        _gradient_records(configuration, gradient_reference, gradient_payload),
        gradient_reference.sha256,
        freeze,
    )
