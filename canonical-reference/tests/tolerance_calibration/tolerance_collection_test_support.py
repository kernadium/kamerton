"""Tiny current-record inputs for exercising diagnostic composition, not SCEN qualification."""

from dataclasses import replace

import numpy as np

from kamerton_canonical.configuration import (
    CONFIGURATION_CONTRACT_ID,
    ConfigurationRecord,
    ExecutionConfiguration,
    configuration_sha256,
    serialize_configuration,
)
from kamerton_canonical.optimizer.cohorts import ALL_COHORTS_ACTIVE
from kamerton_canonical.runner.artifacts.artifact_records import parameter_records
from kamerton_canonical.runner.artifacts.fixture_artifacts import materialize_mode_fixture
from kamerton_canonical.runner.scenarios.scenario_execution import scen_optimizer_configuration
from kamerton_canonical.runner.scenarios.scenario_generation import scenario_definition
from kamerton_canonical.runner.suite.suite_case_material import CaseInputMaterial
from kamerton_canonical.runner.suite.suite_training_generation import _initialize_training
from kamerton_canonical.runner.tolerance_evidence.tolerance_trajectory import (
    ToleranceTrajectoryInputs,
)
from kamerton_canonical.tensorpack import encode_tensorpack
from tests.engine.graph_test_support import configuration, parameters, workload


def tiny_training_material(roster: str = "1-adv") -> CaseInputMaterial:
    """Use the existing case/state owners with deliberately tiny authored test data."""
    original = scenario_definition(roster)
    model = configuration(block_count=2, output_bias=original.graph_configuration.output_bias)
    work = workload(original.workload_configuration.loss_identity)
    definition = replace(original, graph_configuration=model, workload_configuration=work)
    optimizer = (
        None
        if definition.optimizer_variant is None
        else scen_optimizer_configuration(definition.optimizer_variant)
    )
    record = ConfigurationRecord(
        contract_id=CONFIGURATION_CONTRACT_ID,
        model_configuration=model,
        workload_configuration=work,
        optimizer_configuration=optimizer,
        execution_configuration=ExecutionConfiguration(
            engine_id="none",
            backend_id="none",
            provider_id="none",
            configuration_id="diagnostic_composition_control",
            target_id="none",
            device_id="none",
            master_dtype="fp32",
            compute_dtype="bf16",
            accumulation_dtype="fp64",
            storage_dtype="bf16",
            materialization_permission="none",
        ),
    )
    source = np.array([[0.25, -0.5], [0.75, 1]], dtype=np.float32)
    target = (
        source if work.loss_identity == "mean_squared_error" else np.array([0, 1], dtype=np.uint32)
    )
    logical = materialize_mode_fixture(model, work, source, target, "fp32")
    effective = materialize_mode_fixture(model, work, source, target, "bf16")
    payload = serialize_configuration(record)
    registry = parameters(model)
    return CaseInputMaterial(
        definition=definition,
        numeric_mode="bf16",
        configuration_record=record,
        configuration_payload=payload,
        configuration_byte_count=len(payload),
        configuration_digest=configuration_sha256(payload),
        optimizer_configuration=optimizer,
        input_tensor=effective.input_tensor,
        target=effective.target,
        parameter_registry=registry,
        logical_input_payload=encode_tensorpack((logical.input_record,)),
        logical_target_payload=encode_tensorpack((logical.target_record,)),
        effective_input_payload=encode_tensorpack((effective.input_record,)),
        effective_target_payload=encode_tensorpack((effective.target_record,)),
        initial_parameters_payload=encode_tensorpack(parameter_records(model, registry)),
        adversarial_fixture=None,
    )


def tiny_training_inputs(material: CaseInputMaterial) -> ToleranceTrajectoryInputs:
    """Create an actual new initial state with the current record/optimizer owners."""
    return ToleranceTrajectoryInputs(
        material, _initialize_training(material), None, (ALL_COHORTS_ACTIVE,)
    )
