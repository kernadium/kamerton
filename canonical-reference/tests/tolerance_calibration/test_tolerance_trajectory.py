"""Finite-trajectory tolerance controls over authenticated saved reset inputs."""

import hashlib
from collections.abc import Mapping
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest

from kamerton_canonical.configuration import (
    ConfigurationRecord,
    ModelConfiguration,
    OptimizerConfiguration,
    plan_parameter_shapes,
)
from kamerton_canonical.data_type import FloatTensor, Target
from kamerton_canonical.engine.inference import ForwardResult
from kamerton_canonical.engine.training import BackwardResult
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.kernels.tolerance_arithmetic import TOLERANCE_PROFILES, ToleranceProfile
from kamerton_canonical.optimizer.cohorts import ALL_COHORTS_ACTIVE, FreezeSelection
from kamerton_canonical.optimizer.neuron_reset.neuron_reset import (
    NeuronResetRequest,
    NeuronResetResult,
    OptimizerNeuronResetPorts,
    reset_neurons,
)
from kamerton_canonical.optimizer.ports import (
    OPTIMIZER_RESET_CONFIGURATION_IDENTITY,
    OptimizerResetMaterialRequest,
    OptimizerResetSelection,
    optimizer_reset_prng_semantics_id,
)
from kamerton_canonical.optimizer.update.core import OptimizerStepRequest, OptimizerStepResult
from kamerton_canonical.runner.artifacts.phase_artifacts import ScenVariantId
from kamerton_canonical.runner.optimizer_composition.optimizer_composition import (
    canonical_optimizer_parameter_registry_port,
)
from kamerton_canonical.runner.optimizer_composition.optimizer_reset_material import (
    OptimizerResetAuthority,
    canonical_optimizer_reset_material_provider,
)
from kamerton_canonical.runner.protocol.protocol_records import encode_freeze_selection_json
from kamerton_canonical.runner.suite.suite_training_generation import (
    _FREEZE_APPLY_NUMBER,
    EncodedOptimizerState,
)
from kamerton_canonical.runner.tolerance_evidence import tolerance_trajectory as trajectory
from kamerton_canonical.runner.tolerance_evidence import tolerance_variants as variants
from kamerton_canonical.runner.tolerance_evidence.tolerance_variants import (
    ToleranceEvaluationSelection,
    ToleranceGraphEvaluation,
)
from kamerton_canonical.tensorpack import TensorDType, TensorRecord
from tests.tolerance_calibration.tolerance_collection_test_support import (
    tiny_training_inputs,
    tiny_training_material,
)


def _trajectory_inputs(roster: str) -> trajectory.ToleranceTrajectoryInputs:
    inputs = tiny_training_inputs(tiny_training_material(roster))
    count = 1 if roster == "1-adv" else 4
    return replace(
        inputs,
        reset_provider=None if count == 1 else cast(trajectory.RetainedResetProvider, object()),
        freeze_selections=tuple(
            FreezeSelection(update_cohort_ordinals=("0",))
            if number == _FREEZE_APPLY_NUMBER
            else ALL_COHORTS_ACTIVE
            for number in range(1, count + 1)
        ),
    )


@pytest.mark.parametrize("profile", TOLERANCE_PROFILES, ids=("A", "P", "F", "T"))
@pytest.mark.parametrize("roster", ("1-adv", "2a", "2b", "3"), ids=("single", "mse", "ce", "q8"))
def test_should_own_variant_state_when_finite_trajectory_dispatches_existing_owners(
    monkeypatch: pytest.MonkeyPatch,
    profile: ToleranceProfile,
    roster: str,
) -> None:
    # Given: tiny real state construction, with graph/update/reset numerical seams instrumented.
    inputs = _trajectory_inputs(roster)
    observed: list[FreezeSelection] = []
    caches: list[ToleranceGraphEvaluation] = []

    def graph(
        config: ConfigurationRecord,
        values: Mapping[str, FloatTensor],
        source: FloatTensor,
        target: Target,
        selection: ToleranceEvaluationSelection,
    ) -> ToleranceGraphEvaluation:
        assert config == inputs.material.configuration_record and selection.profile == profile
        assert source is inputs.material.input_tensor and target is inputs.material.target
        result = ToleranceGraphEvaluation(
            profile,
            cast(ForwardResult, None),
            cast(BackwardResult, SimpleNamespace(gradient_registry=values)),
        )
        caches.append(result)
        return result

    def apply(
        *,
        graph_configuration: ModelConfiguration,
        optimizer_configuration: OptimizerConfiguration,
        request: OptimizerStepRequest,
        high_precision_between_stores: bool,
    ) -> OptimizerStepResult:
        assert high_precision_between_stores is (profile == "T")
        assert graph_configuration == inputs.material.definition.graph_configuration
        assert optimizer_configuration == inputs.material.optimizer_configuration
        observed.append(request.freeze_selection)
        ages = replace(
            request.optimizer_state.cohort_ages,
            update_count=request.optimizer_state.cohort_ages.update_count + 1,
        )
        return OptimizerStepResult(
            parameter_registry=request.parameter_registry,
            optimizer_state=replace(request.optimizer_state, cohort_ages=ages),
        )

    resets: list[int] = []

    def reset(
        selected: trajectory.ToleranceTrajectoryInputs,
        current: tuple[Mapping[str, FloatTensor], EncodedOptimizerState],
    ) -> tuple[NeuronResetResult, EncodedOptimizerState]:
        assert selected is inputs
        values, state = current
        resets.append(state.state.cohort_ages.update_count)
        return cast(NeuronResetResult, SimpleNamespace(parameter_registry=values)), state

    monkeypatch.setattr(trajectory, "evaluate_tolerance_variant", graph)
    monkeypatch.setattr(trajectory, "apply_step", apply)
    monkeypatch.setattr(trajectory, "_reset_trajectory", reset)
    # When: each recipe evolves its own finite trajectory through the ordinary R32 update seam.
    steps = trajectory.evaluate_tolerance_trajectory(inputs, profile)
    # Then: supplied freezes, separate caches and actual after-apply02 reset handoff are preserved.
    assert observed == list(inputs.freeze_selections) and len(steps) == len(observed)
    assert len({id(value) for value in caches}) == len(steps)
    assert steps[0].starting_state is inputs.initialization.optimizer_state
    assert steps[0].starting_state.state.cohort_ages.update_count == 0
    assert steps[-1].state.state.cohort_ages.update_count == len(steps)
    assert resets == ([] if roster == "1-adv" else [2])
    if roster != "1-adv":
        assert steps[1].reset is not None and steps[2].starting_state is steps[1].reset[1]


@pytest.mark.parametrize(
    "mutation",
    ("empty", "wrong-roster", "wrong-profile", "missing-reset"),
    ids=("empty", "roster", "profile", "reset"),
)
def test_should_refuse_adjacent_scope_when_trajectory_inventory_is_invalid(mutation: str) -> None:
    # Given: a tiny valid four-apply source fixture and one invalid adjacent scope.
    inputs = _trajectory_inputs("2a")
    if mutation == "empty":
        inputs = replace(inputs, freeze_selections=())
    elif mutation == "wrong-roster":
        definition = replace(inputs.material.definition, roster_id="4")
        inputs = replace(inputs, material=replace(inputs.material, definition=definition))
    elif mutation == "missing-reset":
        inputs = replace(inputs, reset_provider=None)
    # When: the existing trajectory receives an unadmitted scope.
    with pytest.raises(CanonicalReferenceError):
        # Then: refusal precedes any numerical graph/update execution.
        trajectory.evaluate_tolerance_trajectory(
            inputs, cast(ToleranceProfile, "SGR") if mutation == "wrong-profile" else "A"
        )


@pytest.mark.parametrize(
    "mutation",
    ("none", "missing-freeze", "spliced-freeze", "missing-reset"),
    ids=("valid", "missing", "splice", "reset"),
)
def test_should_authenticate_freeze_inventory_when_saved_state_is_prepared(
    monkeypatch: pytest.MonkeyPatch,
    mutation: str,
) -> None:
    # Given: actual tiny encoded state and supplied freezes, not expected post-step state.
    inputs = _trajectory_inputs("2b")
    initial = inputs.initialization
    state = initial.optimizer_state
    payloads = {
        "initialization_record": initial.initialization_record_payload,
        "initial_optimizer_state": state.descriptor_payload,
        "initial_optimizer_state_tensorpack": state.state_tensorpack_payload,
        "initial_neuron_reset_ledger": state.ledger_payload,
        "neuron_reset_event": b"mocked retained reset carrier",
        **{
            f"apply{number:02d}_freeze_selection": encode_freeze_selection_json(
                inputs.material.definition.graph_configuration, freeze
            )
            for number, freeze in enumerate(inputs.freeze_selections, 1)
        },
    }
    if mutation == "missing-freeze":
        del payloads["apply02_freeze_selection"]
    elif mutation == "spliced-freeze":
        payloads["apply02_freeze_selection"] += b"splice"
    elif mutation == "missing-reset":
        del payloads["neuron_reset_event"]
    monkeypatch.setattr(
        trajectory, "_saved_reset_provider", lambda *_arguments: inputs.reset_provider
    )
    # When: existing state/lineage/freeze decoders consume the saved inputs.
    if mutation == "none":
        result = trajectory.prepare_tolerance_trajectory(
            inputs.material, payloads, inputs.material.parameter_registry
        )
        # Then: every supplied freeze and initial state is joined before dispatch.
        assert result.freeze_selections == inputs.freeze_selections
        assert (
            result.initialization.optimizer_state.state_tensorpack_payload
            == state.state_tensorpack_payload
        )
    else:
        with pytest.raises(CanonicalReferenceError):
            trajectory.prepare_tolerance_trajectory(
                inputs.material, payloads, inputs.material.parameter_registry
            )


@pytest.mark.parametrize(
    "variant", (None, "adamw32_cross_entropy_output_bias"), ids=("absent", "explicit-ce")
)
def test_should_require_ce_variant_when_existing_phase_owner_projects_stored_records(
    monkeypatch: pytest.MonkeyPatch,
    variant: str | None,
) -> None:
    # Given: a synthetic CE result and actual tiny configuration; no graph evaluation occurs.
    inputs = _trajectory_inputs("2b")
    graph = ToleranceGraphEvaluation("A", cast(ForwardResult, None), cast(BackwardResult, None))
    loss = TensorRecord(name="loss", dtype=TensorDType.FP32, shape=(), payload=b"\0" * 4)
    observed: list[str] = []

    def records(*_arguments: object, variant_id: str, comparison_sites: tuple[str, ...]) -> object:
        assert comparison_sites
        observed.append(variant_id)
        return SimpleNamespace(stored=(loss,))

    monkeypatch.setattr(variants, "forward_phase_records", records)
    monkeypatch.setattr(variants, "backward_phase_records", records)
    # When: the original owning mapper receives a CE scope with or without its case variant.
    if variant is None:
        with pytest.raises(CanonicalReferenceError, match="CE records require"):
            trajectory.tolerance_graph_records(inputs.material.configuration_record, graph)
    else:
        result = trajectory.tolerance_graph_records(
            inputs.material.configuration_record, graph, variant_id=cast(ScenVariantId, variant)
        )
        # Then: explicit authenticated CE selection reaches both existing phase projections.
        assert result == (loss, loss) and observed == [variant, variant]


def _real_reset_result(
    inputs: trajectory.ToleranceTrajectoryInputs, coordinates: tuple[tuple[int, int], ...]
) -> NeuronResetResult:
    material = inputs.material
    initial = inputs.initialization
    assert material.optimizer_configuration is not None
    authority = OptimizerResetAuthority(
        configuration_payload=material.configuration_payload,
        configuration_byte_count=material.configuration_byte_count,
        configuration_digest=material.configuration_digest,
        initialization_record_payload=initial.initialization_record_payload,
        initialization_record_byte_count=len(initial.initialization_record_payload),
        initialization_record_digest=initial.initialization_record_sha256,
    )
    request = NeuronResetRequest(
        configuration_identity=OPTIMIZER_RESET_CONFIGURATION_IDENTITY,
        configuration_digest=material.configuration_digest,
        current_parameter_generation_id=initial.optimizer_state.state.parameter_generation_id,
        parameter_seed_identity=f"0x{material.definition.initialization_input.parameter_seed:016x}",
        selected_coordinates=coordinates,
        neuron_reset_generation_ledger_payload=initial.optimizer_state.ledger_payload,
        neuron_reset_generation_ledger_sha256=hashlib.sha256(
            initial.optimizer_state.ledger_payload
        ).hexdigest(),
        initialization_event_identity_sha256=initial.initialization_record_sha256,
        action_identity_sha256=material.configuration_digest,
        policy_identity_sha256=None,
        prng_semantics_id=optimizer_reset_prng_semantics_id(),
    )
    return reset_neurons(
        parameter_plan=plan_parameter_shapes(material.definition.graph_configuration),
        optimizer_configuration=material.optimizer_configuration,
        current=(material.parameter_registry, initial.optimizer_state.state),
        request=request,
        ports=OptimizerNeuronResetPorts(
            parameter_registry_port=canonical_optimizer_parameter_registry_port(),
            reset_material_provider=canonical_optimizer_reset_material_provider(
                authority=authority
            ),
        ),
    )


def test_should_replay_saved_reset_slices_and_refuse_tampering_when_trajectory_resets() -> None:
    # Given: a real single-slice reset event and its saved post-reset parameters for a 2a fixture.
    inputs = _trajectory_inputs("2a")
    material = inputs.material
    initial = inputs.initialization
    first_reset = _real_reset_result(inputs, ((0, 0),))
    payloads = {
        "initialization_record": initial.initialization_record_payload,
        "neuron_reset_event": first_reset.event_payload,
    }
    provider = trajectory._saved_reset_provider(material, payloads, first_reset.parameter_registry)
    # When: the retained provider replays the saved reset through _reset_trajectory, and when
    # selection, saved slice bytes, multi-slice events, or missing providers are presented.
    replayed, encoded = trajectory._reset_trajectory(
        replace(inputs, reset_provider=provider),
        (material.parameter_registry, initial.optimizer_state),
    )
    bad_params = {
        **dict(first_reset.parameter_registry),
        "blocks.00000000.up_projection.weight": first_reset.parameter_registry[
            "blocks.00000000.up_projection.weight"
        ]
        + np.float32(1.0),
    }
    tampered_provider = trajectory._saved_reset_provider(material, payloads, bad_params)
    two_slice_reset = _real_reset_result(inputs, ((0, 0), (1, 0)))
    # Then: exact saved bytes replay cleanly while tampering, wrong selection, multi-slice,
    # and missing-provider requests all fail closed.
    assert replayed.event_sha256 == first_reset.event_sha256
    assert (
        encoded.state.parameter_generation_id == first_reset.optimizer_state.parameter_generation_id
    )
    with pytest.raises(CanonicalReferenceError, match="differ from original event hashes"):
        trajectory._reset_trajectory(
            replace(inputs, reset_provider=tampered_provider),
            (material.parameter_registry, initial.optimizer_state),
        )
    wrong_request = OptimizerResetMaterialRequest(
        configuration_identity=OPTIMIZER_RESET_CONFIGURATION_IDENTITY,
        configuration_digest=material.configuration_digest,
        current_parameter_generation_id=initial.optimizer_state.state.parameter_generation_id,
        parameter_seed_identity=f"0x{material.definition.initialization_input.parameter_seed:016x}",
        initialization_lineage_identity_sha256=initial.initialization_record_sha256,
        selections=(
            OptimizerResetSelection(
                block_number=provider.event_slice.block_number,
                intermediate_index=provider.event_slice.intermediate_index,
                update_cohort_ordinal=provider.event_slice.update_cohort_ordinal,
                neuron_reset_generation=provider.event_slice.neuron_reset_generation + 1,
            ),
        ),
        prng_semantics_id=optimizer_reset_prng_semantics_id(),
    )
    with pytest.raises(CanonicalReferenceError, match="selection/generation differs"):
        provider.materialize_reset_material(wrong_request)
    with pytest.raises(CanonicalReferenceError, match="sole original selection"):
        trajectory._saved_reset_provider(
            material,
            {**payloads, "neuron_reset_event": two_slice_reset.event_payload},
            two_slice_reset.parameter_registry,
        )
    with pytest.raises(CanonicalReferenceError, match="lacks its optimizer"):
        trajectory._reset_trajectory(
            replace(inputs, reset_provider=None),
            (material.parameter_registry, initial.optimizer_state),
        )


@pytest.mark.parametrize(
    ("mutation", "pattern"),
    (
        pytest.param("unsupported-mode", "selected BF16 or FP32 training case", id="fp16-mode"),
        pytest.param("lineage-mismatch", "lineage differs", id="lineage-mismatch"),
    ),
)
def test_should_refuse_wrong_mode_or_lineage_when_saved_trajectory_is_prepared(
    mutation: str, pattern: str
) -> None:
    # Given: a training fixture mutated to an unsupported mode or a foreign initialization record.
    inputs = _trajectory_inputs("1-adv")
    initial = inputs.initialization
    state = initial.optimizer_state
    material = (
        replace(inputs.material, numeric_mode=cast(Any, "fp16"))
        if mutation == "unsupported-mode"
        else inputs.material
    )
    payloads = {
        "initialization_record": b"foreign-init"
        if mutation == "lineage-mismatch"
        else initial.initialization_record_payload,
        "initial_optimizer_state": state.descriptor_payload,
        "initial_optimizer_state_tensorpack": state.state_tensorpack_payload,
        "initial_neuron_reset_ledger": state.ledger_payload,
        "apply01_freeze_selection": encode_freeze_selection_json(
            inputs.material.definition.graph_configuration, inputs.freeze_selections[0]
        ),
    }
    # When: saved trajectory preparation authenticates mode and initialization lineage.
    with pytest.raises(CanonicalReferenceError, match=pattern):
        # Then: unsupported modes and mismatched lineage hashes refuse immediately.
        trajectory.prepare_tolerance_trajectory(material, payloads, None)
    # And: FP32 mode with authentic lineage is accepted for FP32 witness collection.
    if mutation == "unsupported-mode":
        fp32_prepared = trajectory.prepare_tolerance_trajectory(
            replace(inputs.material, numeric_mode="fp32"), payloads, None
        )
        assert fp32_prepared.material.numeric_mode == "fp32"
