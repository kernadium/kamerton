"""Authenticate original selftest case1a product inputs before native JAX work."""

import hashlib
from dataclasses import asdict, dataclass, replace

from kamerton_canonical.configuration import ExecutionConfiguration
from kamerton_canonical.runner.protocol.request_records import RequestArtifactReference
from kamerton_python_shared.runner.artifact_formats import TENSORPACK_FORMAT

from kamerton_jax.configuration import (
    ConfigurationRecord,
    parse_configuration,
    validate_configuration,
)
from kamerton_jax.engine._configuration import reauthenticate_configuration
from kamerton_jax.engine.differentiation.autodiff_configuration import (
    require_jax_grad_configuration,
)
from kamerton_jax.engine.parameters.graph_parameters import authenticate_graph_parameters

from .._ordinary_admission import ORDINARY_BUDGET
from .._ordinary_graph import GraphInputs, source_record
from .selftest_fixtures import BuildSelftestFixtures


@dataclass(frozen=True, slots=True)
class PreparedGraphSelftest:
    configuration: ConfigurationRecord
    inputs: GraphInputs
    batch_identity: str


def prepare_graph_selftest(fixtures: BuildSelftestFixtures) -> PreparedGraphSelftest:
    """Preserve producer payloads; only the independently admitted execution route changes."""
    case = fixtures.case("1a", fixtures.execution.compute_dtype)
    configuration_bytes = fixtures.case_artifact(case, "configuration")
    original = validate_configuration(
        parse_configuration(
            configuration_bytes,
            expected_byte_count=len(configuration_bytes),
            expected_sha256=hashlib.sha256(configuration_bytes).hexdigest(),
        )
    )
    configuration, _identity = reauthenticate_configuration(
        replace(
            original, execution_configuration=ExecutionConfiguration(**asdict(fixtures.execution))
        )
    )
    require_jax_grad_configuration(configuration)
    payloads = {
        "parameters": fixtures.case_artifact(case, "initial_parameters"),
        "input": fixtures.case_artifact(case, "logical_input"),
        "target": fixtures.case_artifact(case, "logical_target"),
    }
    parameter_digest = hashlib.sha256(payloads["parameters"]).hexdigest()
    parameter_artifact = authenticate_graph_parameters(
        configuration, payloads["parameters"], parameter_digest, ORDINARY_BUDGET
    )
    inputs = {}
    for name in ("input", "target"):
        payload = payloads[name]
        reference = RequestArtifactReference(
            name=name,
            contract_id=TENSORPACK_FORMAT[0],
            media_type=TENSORPACK_FORMAT[1],
            path=name + ".tensorpack",
            byte_count=str(len(payload)),
            sha256=hashlib.sha256(payload).hexdigest(),
        )
        inputs[name] = source_record(configuration, reference, payload)
    return PreparedGraphSelftest(
        configuration,
        GraphInputs(payloads["parameters"], parameter_artifact, inputs["input"], inputs["target"]),
        hashlib.sha256(payloads["input"]).hexdigest(),
    )
