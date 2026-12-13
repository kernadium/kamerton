"""Join current authenticated case inputs for fixed-profile diagnostic collection."""

from dataclasses import replace

import numpy as np

from kamerton_canonical.data_type import FloatTensor, Target, immutable_float_tensor
from kamerton_canonical.diagnostics.tolerance_calibration_records import calibrated_record_values
from kamerton_canonical.runner.artifacts.artifact_records import (
    parameter_records,
    parameters_from_records,
)
from kamerton_canonical.runner.artifacts.fixture_artifacts import materialize_mode_fixture
from kamerton_canonical.runner.optimizer_composition.optimizer_composition import (
    validate_optimizer_state,
)
from kamerton_canonical.runner.optimizer_composition.optimizer_stored_comparison import (
    stored_optimizer_members,
    stored_optimizer_result,
)
from kamerton_canonical.runner.scenarios.scenario_execution import scen_optimizer_configuration
from kamerton_canonical.runner.scenarios.scenario_generation import scenario_definition
from kamerton_canonical.runner.suite.suite_case_material import CaseInputMaterial
from kamerton_canonical.runner.suite.suite_training_generation import _FOUR_APPLY_COUNT
from kamerton_canonical.runner.tolerance_evidence.tolerance_projection import JoinedProjectionRole
from kamerton_canonical.runner.tolerance_evidence.tolerance_trajectory import (
    ToleranceTrajectoryInputs,
    prepare_tolerance_trajectory,
)
from kamerton_canonical.tensorpack import (
    TensorDType,
    TensorRecord,
    encode_tensorpack,
)
from witnesses.pytorch_witnesses.pytorch_suite import WitnessCase, WitnessSuite
from witnesses.tolerance_calibration.tolerance_calibration_assets import (
    CalibrationAuthorityData,
    CalibrationRoleAuthority,
)

_COHORT_NAMES = frozenset(
    {"optimizer_state.first_beta_product", "optimizer_state.second_beta_product"}
)


def _canonical_families(
    suite: WitnessSuite, case: WitnessCase, phase_index: int
) -> dict[str, tuple[TensorRecord, ...]]:
    phase = case.phases[phase_index]
    graph = tuple(
        record
        for role in (phase.expected_forward_role, phase.expected_backward_role)
        for record in suite.tensorpack(case.reference(role))
    )
    if case.configuration.optimizer_configuration is None:
        return {"graph": graph}
    members = stored_optimizer_members(
        phase.phase_id, lambda role: suite.payload(case.reference(role))
    )
    result, _ = stored_optimizer_result(suite.payload(case.reference("configuration")), members)
    model = case.configuration.model_configuration
    first, second = validate_optimizer_state(
        graph_configuration=model,
        optimizer_configuration=case.configuration.optimizer_configuration,
        parameter_registry=result.parameter_registry,
        optimizer_state=result.optimizer_state,
    )
    return {
        "graph": graph,
        "masters": parameter_records(model, result.parameter_registry),
        "moments": tuple(
            replace(record, name=record.name + "." + suffix)
            for suffix, registry in (("first_moment", first), ("second_moment", second))
            for record in parameter_records(model, registry)
        ),
        "cohort": tuple(
            record
            for record in suite.tensorpack(
                case.reference(phase.phase_id + "_next_optimizer_state_tensorpack")
            )
            if record.name in _COHORT_NAMES
        ),
    }


def calibration_role_authority(
    suite: WitnessSuite,
    case: WitnessCase,
    role: JoinedProjectionRole,
    *,
    authority: CalibrationRoleAuthority | None = None,
) -> CalibrationAuthorityData:
    """Use one request's validated immutable owners without re-decoding per stored role."""
    selected = CalibrationRoleAuthority(suite) if authority is None else authority
    if selected.suite is not suite:
        raise ValueError("calibration authority belongs to a different suite/run")
    return selected.resolve(case, role)


def _logical_record(suite: WitnessSuite, case: WitnessCase, role: str, name: str) -> TensorRecord:
    records = suite.tensorpack(case.reference(role))
    if len(records) != 1 or records[0].name != name:
        raise ValueError("fixed-profile logical input must contain its sole named record")
    return records[0]


def _logical_inputs(suite: WitnessSuite, case: WitnessCase) -> tuple[FloatTensor, Target]:
    source = _logical_record(suite, case, "logical_input", "input")
    target = _logical_record(suite, case, "logical_target", "target")
    if source.dtype is not TensorDType.FP32:
        raise ValueError("fixed-profile logical source requires FP32 storage")
    input_values = immutable_float_tensor(calibrated_record_values(source)[0].astype(np.float32))
    if target.dtype is TensorDType.UINT32:
        target_values: Target = np.frombuffer(target.payload, dtype="<u4").reshape(target.shape)
    elif target.dtype is TensorDType.FP32:
        target_values = immutable_float_tensor(
            calibrated_record_values(target)[0].astype(np.float32)
        )
    else:
        raise ValueError("fixed-profile logical target storage differs")
    return input_values, target_values


def tolerance_input_roles(case: WitnessCase) -> tuple[str, ...]:
    roles = [
        "configuration",
        "initial_parameters",
        "logical_input",
        "logical_target",
        "effective_input",
        "effective_target",
    ]
    if case.configuration.optimizer_configuration is not None:
        roles.extend(
            (
                "initialization_record",
                "initial_optimizer_state",
                "initial_optimizer_state_tensorpack",
                "initial_neuron_reset_ledger",
            )
        )
        roles.extend(f"{phase.phase_id}_freeze_selection" for phase in case.phases)
        if len(case.phases) == _FOUR_APPLY_COUNT:
            roles.extend(("neuron_reset_event", "reset_parameters"))
    return tuple(roles)


def load_tolerance_case(
    suite: WitnessSuite, case: WitnessCase
) -> tuple[CaseInputMaterial, ToleranceTrajectoryInputs | None]:
    """Consume actual generated suite inputs, never expected intermediate or final state."""
    definition = scenario_definition(case.manifest.roster_id)
    config = case.configuration
    optimizer = (
        None
        if definition.optimizer_variant is None
        else scen_optimizer_configuration(definition.optimizer_variant)
    )
    mode = case.manifest.numeric_mode
    if (
        case not in suite.cases
        or mode not in ("bf16", "fp32")
        or case.manifest.variant_id != definition.variant_id
        or config.model_configuration != definition.graph_configuration
        or config.workload_configuration != definition.workload_configuration
        or config.optimizer_configuration != optimizer
        or config.execution_configuration.compute_dtype != mode
        or config.execution_configuration.storage_dtype != mode
        or config.execution_configuration.master_dtype != "fp32"
    ):
        raise ValueError("fixed-profile case differs from its current declared numeric scope")
    payloads = {role: suite.payload(case.reference(role)) for role in tolerance_input_roles(case)}
    source, target = _logical_inputs(suite, case)
    fixture = materialize_mode_fixture(
        definition.graph_configuration, definition.workload_configuration, source, target, mode
    )
    if (
        encode_tensorpack((fixture.input_record,)) != payloads["effective_input"]
        or encode_tensorpack((fixture.target_record,)) != payloads["effective_target"]
    ):
        raise ValueError("fixed-profile effective input does not match its logical source")
    material = CaseInputMaterial(
        definition=definition,
        numeric_mode=mode,
        configuration_record=config,
        configuration_payload=payloads["configuration"],
        configuration_byte_count=len(payloads["configuration"]),
        configuration_digest=case.reference("configuration").sha256,
        optimizer_configuration=optimizer,
        input_tensor=fixture.input_tensor,
        target=fixture.target,
        parameter_registry=parameters_from_records(
            definition.graph_configuration, suite.tensorpack(case.reference("initial_parameters"))
        ),
        logical_input_payload=payloads["logical_input"],
        logical_target_payload=payloads["logical_target"],
        effective_input_payload=payloads["effective_input"],
        effective_target_payload=payloads["effective_target"],
        initial_parameters_payload=payloads["initial_parameters"],
        adversarial_fixture=None,
    )
    reset = (
        parameters_from_records(
            definition.graph_configuration,
            suite.tensorpack(case.reference("reset_parameters")),
        )
        if len(case.phases) == _FOUR_APPLY_COUNT
        else None
    )
    trajectory = (
        prepare_tolerance_trajectory(material, payloads, reset) if optimizer is not None else None
    )
    return material, trajectory
