"""Focused composition tests for in-memory SCEN-001 scenario execution."""

from dataclasses import replace
from typing import cast

import numpy as np
import pytest

from kamerton_canonical.configuration import ModelConfiguration, WorkloadConfiguration
from kamerton_canonical.data_type import NumericMode
from kamerton_canonical.engine import parameter_specs
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.optimizer.cohorts import ALL_COHORTS_ACTIVE, FreezeSelection
from kamerton_canonical.optimizer.update.core import OptimizerStepResult
from kamerton_canonical.optimizer.update.transaction_generation import (
    OptimizerOnlyContext,
    OptimizerPhaseContext,
)
from kamerton_canonical.runner.optimizer_composition.optimizer_composition import (
    create_state,
    optimizer_phase_context,
)
from kamerton_canonical.runner.scenarios.scenario_execution import (
    GraphPhaseExecution,
    ScenarioGraphRequest,
    ScenarioTrainingRequest,
    TrainingStepExecution,
    TrainingStepFingerprint,
    execute_graph_phase,
    execute_training_step,
    scen_optimizer_configuration,
    training_step_fingerprint,
    verify_phase_composition,
)
from kamerton_canonical.tensorpack import TensorDType, TensorRecord, encode_tensorpack

_FORWARD_SITE_COUNT = 3
_CONFIGURATION_SHA256 = "c" * 64


def _configuration() -> ModelConfiguration:
    return ModelConfiguration(
        input_width=3,
        model_width=3,
        intermediate_width=4,
        block_count=2,
        output_width=2,
        rms_epsilon=2.0**-20,
        output_bias=False,
    )


def _workload() -> WorkloadConfiguration:
    return WorkloadConfiguration(batch_size=2, loss_identity="softmax_cross_entropy")


def _parameters(configuration: ModelConfiguration) -> dict[str, np.ndarray]:
    values: dict[str, np.ndarray] = {}
    for number, spec in enumerate(parameter_specs(configuration), start=1):
        if spec.kind == "normalization_scale":
            values[spec.name] = np.ones(spec.shape, dtype=np.float32)
        else:
            values[spec.name] = np.full(spec.shape, number / 128.0, dtype=np.float32)
    return values


def _inputs() -> tuple[np.ndarray, np.ndarray]:
    return (
        np.asarray([[0.25, -0.5, 0.75], [-0.125, 0.375, -0.625]], dtype=np.float32),
        np.asarray([0, 1], dtype=np.uint32),
    )


def _phase_context() -> OptimizerPhaseContext:
    input_tensor, target = _inputs()
    payloads = tuple(
        encode_tensorpack(
            (TensorRecord(name=name, dtype=dtype, shape=value.shape, payload=value.tobytes()),)
        )
        for name, dtype, value in (
            ("input", TensorDType.FP32, input_tensor),
            ("target", TensorDType.UINT32, target),
        )
    )
    return optimizer_phase_context(_CONFIGURATION_SHA256, *payloads)


def test_should_refuse_operator_only_context_when_graph_training_is_requested() -> None:
    # Given: valid graph inputs and state, but only optimizer-local diagnostic context
    configuration = _configuration()
    parameters = _parameters(configuration)
    inputs, target = _inputs()
    optimizer = scen_optimizer_configuration("adamw32")
    state = create_state(
        graph_configuration=configuration,
        optimizer_configuration=optimizer,
        parameter_registry=parameters,
    )
    request = ScenarioTrainingRequest(
        graph_request=ScenarioGraphRequest(
            graph_configuration=configuration,
            workload_configuration=_workload(),
            variant_id="benign_cross_entropy_biasless",
            parameter_registry=parameters,
            input_tensor=inputs,
            target=target,
            numeric_mode="bf16",
            batch_identity="scope",
            configuration_sha256=_CONFIGURATION_SHA256,
        ),
        optimizer_configuration=optimizer,
        optimizer_state=state,
        freeze_selection=ALL_COHORTS_ACTIVE,
        phase_context=cast(OptimizerPhaseContext, OptimizerOnlyContext()),
    )
    # When: native graph training authenticates its phase-origin boundary
    # Then: an operator-only context cannot be treated as graph composition evidence
    with pytest.raises(CanonicalReferenceError, match="graph-backed phase context"):
        execute_training_step(request)
    assert state.cohort_ages.update_count == 0


class WhenGraphAndTrainingPhasesExecute:
    @pytest.mark.parametrize("numeric_mode", ("bf16", "fp32"), ids=("bf16", "fp32"))
    def should_materialize_every_selected_phase_record_when_traced(
        self, numeric_mode: NumericMode
    ) -> None:
        # Given: one complete two-block SCEN graph and deterministic fixture
        configuration = _configuration()
        parameters = _parameters(configuration)
        input_tensor, target = _inputs()

        # When: forward and backward run with required trace capture
        result = execute_graph_phase(
            ScenarioGraphRequest(
                graph_configuration=configuration,
                workload_configuration=_workload(),
                variant_id="benign_cross_entropy_biasless",
                parameter_registry=parameters,
                input_tensor=input_tensor,
                target=target,
                numeric_mode=numeric_mode,
                batch_identity=f"test-{numeric_mode}",
                configuration_sha256=_CONFIGURATION_SHA256,
            )
        )

        # Then: all selected sites have one stored and one binary64 companion record
        assert len(result.forward_records.stored) == _FORWARD_SITE_COUNT
        assert len(result.backward_records.stored) == 2 + len(tuple(parameter_specs(configuration)))
        assert tuple(record.name for record in result.forward_records.stored) == (
            "blocks.00000000.next_residual_stream",
            "blocks.00000001.next_residual_stream",
            "logits",
        )

    def should_match_independent_whole_step_bytes_when_composed(self) -> None:
        # Given: identical immutable state for isolated and whole-step invocations
        configuration = _configuration()
        parameters = _parameters(configuration)
        input_tensor, target = _inputs()
        optimizer_configuration = scen_optimizer_configuration("adamw32")
        optimizer_state = create_state(
            graph_configuration=configuration,
            optimizer_configuration=optimizer_configuration,
            parameter_registry=parameters,
        )

        # When: the same explicit request is independently executed twice
        first = execute_training_step(
            ScenarioTrainingRequest(
                phase_context=_phase_context(),
                graph_request=ScenarioGraphRequest(
                    graph_configuration=configuration,
                    workload_configuration=_workload(),
                    variant_id="benign_cross_entropy_biasless",
                    parameter_registry=parameters,
                    input_tensor=input_tensor,
                    target=target,
                    numeric_mode="bf16",
                    batch_identity="composition",
                    configuration_sha256=_CONFIGURATION_SHA256,
                ),
                optimizer_configuration=optimizer_configuration,
                optimizer_state=optimizer_state,
                freeze_selection=ALL_COHORTS_ACTIVE,
            )
        )
        second = execute_training_step(
            ScenarioTrainingRequest(
                phase_context=_phase_context(),
                graph_request=ScenarioGraphRequest(
                    graph_configuration=configuration,
                    workload_configuration=_workload(),
                    variant_id="benign_cross_entropy_biasless",
                    parameter_registry=parameters,
                    input_tensor=input_tensor,
                    target=target,
                    numeric_mode="bf16",
                    batch_identity="composition",
                    configuration_sha256=_CONFIGURATION_SHA256,
                ),
                optimizer_configuration=optimizer_configuration,
                optimizer_state=optimizer_state,
                freeze_selection=ALL_COHORTS_ACTIVE,
            )
        )
        first_fingerprint = training_step_fingerprint(configuration, _workload(), first)
        second_fingerprint = training_step_fingerprint(configuration, _workload(), second)

        # Then: every selected phase, master, physical state, and generation byte agrees
        verify_phase_composition(first_fingerprint, second_fingerprint)
        assert first_fingerprint == second_fingerprint

    def should_advance_only_active_cohorts_when_a_complete_cohort_is_frozen(self) -> None:
        # Given: one fresh optimizer state and a valid complete-cohort freeze request
        configuration = _configuration()
        parameters = _parameters(configuration)
        input_tensor, target = _inputs()
        optimizer_configuration = scen_optimizer_configuration("adamw32")
        optimizer_state = create_state(
            graph_configuration=configuration,
            optimizer_configuration=optimizer_configuration,
            parameter_registry=parameters,
        )

        # When: one training step freezes cohort zero
        result = execute_training_step(
            ScenarioTrainingRequest(
                phase_context=_phase_context(),
                graph_request=ScenarioGraphRequest(
                    graph_configuration=configuration,
                    workload_configuration=_workload(),
                    variant_id="benign_cross_entropy_biasless",
                    parameter_registry=parameters,
                    input_tensor=input_tensor,
                    target=target,
                    numeric_mode="fp32",
                    batch_identity="frozen",
                    configuration_sha256=_CONFIGURATION_SHA256,
                ),
                optimizer_configuration=optimizer_configuration,
                optimizer_state=optimizer_state,
                freeze_selection=FreezeSelection(update_cohort_ordinals=("0",)),
            )
        )

        # Then: its product remains one while another active product advances
        products = result.optimizer_step.optimizer_state.cohort_ages.first_beta_product
        assert products[0].view(np.uint32) == np.float32(1.0).view(np.uint32)
        assert products[1].view(np.uint32) == np.float32(0.9).view(np.uint32)


class WhenScenarioExecutionInputsAreInvalid:
    def should_refuse_unknown_optimizer_variant_when_materialized(self) -> None:
        # Given: a variant outside the two SCEN-001 storage choices
        # When: its recipe is requested
        # Then: no local optimizer fallback is invented
        with pytest.raises(CanonicalReferenceError, match="outside"):
            scen_optimizer_configuration("sgd")

    def should_refuse_a_phase_composition_difference_when_verified(self) -> None:
        # Given: one valid fingerprint with a changed parameter generation identity
        configuration = _configuration()
        parameters = _parameters(configuration)
        input_tensor, target = _inputs()
        optimizer_configuration = scen_optimizer_configuration("adamw32")
        state = create_state(
            graph_configuration=configuration,
            optimizer_configuration=optimizer_configuration,
            parameter_registry=parameters,
        )
        execution = execute_training_step(
            ScenarioTrainingRequest(
                phase_context=_phase_context(),
                graph_request=ScenarioGraphRequest(
                    graph_configuration=configuration,
                    workload_configuration=_workload(),
                    variant_id="benign_cross_entropy_biasless",
                    parameter_registry=parameters,
                    input_tensor=input_tensor,
                    target=target,
                    numeric_mode="fp32",
                    batch_identity="mutation",
                    configuration_sha256=_CONFIGURATION_SHA256,
                ),
                optimizer_configuration=optimizer_configuration,
                optimizer_state=state,
                freeze_selection=ALL_COHORTS_ACTIVE,
            )
        )
        fingerprint = training_step_fingerprint(configuration, _workload(), execution)
        changed = replace(fingerprint, parameter_generation_id="0" * 64)

        # When: the mismatched composition is verified
        # Then: exact state identity cannot be rescued by numeric agreement
        with pytest.raises(CanonicalReferenceError, match="differs"):
            verify_phase_composition(fingerprint, changed)

    def should_refuse_inexact_request_and_result_container_types_when_dispatched(self) -> None:
        # Given: ordinary objects substituted at each exact scenario container boundary
        configuration = _configuration()
        optimizer_configuration = scen_optimizer_configuration("adamw32")
        parameters = _parameters(configuration)
        state = create_state(
            graph_configuration=configuration,
            optimizer_configuration=optimizer_configuration,
            parameter_registry=parameters,
        )
        malformed_training = ScenarioTrainingRequest(
            phase_context=_phase_context(),
            graph_request=cast(ScenarioGraphRequest, object()),
            optimizer_configuration=optimizer_configuration,
            optimizer_state=state,
            freeze_selection=ALL_COHORTS_ACTIVE,
        )
        malformed_execution = TrainingStepExecution(
            graph_phase=cast(GraphPhaseExecution, object()),
            optimizer_step=cast(OptimizerStepResult, object()),
        )

        # When: execution, fingerprinting, and composition validate their inputs
        # Then: every substituted container is refused before its contents are consumed
        with pytest.raises(CanonicalReferenceError, match="exact ScenarioGraphRequest"):
            execute_graph_phase(cast(ScenarioGraphRequest, object()))
        with pytest.raises(CanonicalReferenceError, match="exact ScenarioTrainingRequest"):
            execute_training_step(cast(ScenarioTrainingRequest, object()))
        with pytest.raises(CanonicalReferenceError, match="graph_request"):
            execute_training_step(malformed_training)
        with pytest.raises(CanonicalReferenceError, match="graph_configuration"):
            training_step_fingerprint(
                cast(ModelConfiguration, object()), _workload(), malformed_execution
            )
        with pytest.raises(CanonicalReferenceError, match="execution"):
            training_step_fingerprint(
                configuration, _workload(), cast(TrainingStepExecution, object())
            )
        with pytest.raises(CanonicalReferenceError, match="result types"):
            training_step_fingerprint(configuration, _workload(), malformed_execution)
        with pytest.raises(CanonicalReferenceError, match="exact fingerprints"):
            verify_phase_composition(
                cast(TrainingStepFingerprint, object()), cast(TrainingStepFingerprint, object())
            )
