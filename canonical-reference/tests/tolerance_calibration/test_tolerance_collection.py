"""Actual current-state diagnostic collection and refusal of adjacent case joins."""

import hashlib
from dataclasses import replace
from typing import Any, cast

import pytest

from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.runner.artifacts.artifact_records import parameter_records
from kamerton_canonical.runner.protocol.protocol_records import encode_freeze_selection_json
from kamerton_canonical.runner.suite.suite_training_generation import _encoded_state
from kamerton_canonical.runner.tolerance_evidence.tolerance_collection import collect_tolerance_case
from kamerton_canonical.runner.tolerance_evidence.tolerance_state_collection import (
    collect_training_phase,
)
from kamerton_canonical.runner.tolerance_evidence.tolerance_trajectory import (
    evaluate_tolerance_trajectory,
    prepare_tolerance_trajectory,
)
from kamerton_canonical.tensorpack import encode_tensorpack
from tests.tolerance_calibration.test_tolerance_trajectory import _real_reset_result
from tests.tolerance_calibration.tolerance_collection_test_support import (
    tiny_training_inputs,
    tiny_training_material,
)


def test_should_collect_real_own_states_when_all_fixed_recipes_apply_once() -> None:
    # Given: an actual current-record initial state, not saved expected optimizer outputs.
    material = tiny_training_material()
    inputs = tiny_training_inputs(material)
    initial = inputs.initialization.optimizer_state
    # When: the fixed A/P/F recipes and explicit high-precision reference each own their apply.
    collected = collect_tolerance_case(material, inputs)
    # Then: actual complete stores and their input bindings remain separate and reproducible.
    assert tuple(point.profile for point in collected) == ("A", "P", "F", "T", "H2")
    for point in collected:
        assert point.phase_id == "apply01"
        families = dict(point.families)
        assert tuple(families) == ("graph", "masters", "moments", "cohort")
        assert all(records for records in families.values())
        assert tuple(role for role, _ in point.payloads)[:3] == ("state", "descriptor", "ledger")
        payloads = {
            role.removeprefix("input."): raw
            for role, raw in point.payloads
            if role.startswith("input.")
        }
        assert set(payloads) == set(dict(point.input_sha256s))
        assert all(
            hashlib.sha256(payloads[role]).hexdigest() == digest
            for role, digest in point.input_sha256s
        )
        assert dict(point.input_sha256s)["configuration"] == material.configuration_digest
        assert dict(point.payloads)["state"] != initial.state_tensorpack_payload
    assert inputs.initialization.optimizer_state is initial
    assert initial.state.cohort_ages.update_count == 0


@pytest.mark.parametrize(
    "mutation",
    ("other-material", "no-state", "no-freeze"),
    ids=("other-material", "no-state", "no-freeze"),
)
def test_should_refuse_fixed_collection_when_case_join_or_inventory_is_invalid(
    mutation: str,
) -> None:
    # Given: a valid tiny current case and one adjacent malformed collection scope.
    material = tiny_training_material()
    inputs = tiny_training_inputs(material)
    if mutation == "other-material":
        inputs = replace(inputs, material=replace(material))
    elif mutation == "no-freeze":
        inputs = replace(inputs, freeze_selections=())
    # When: collection attempts to use another case owner or incomplete phase inventory.
    with pytest.raises(CanonicalReferenceError):
        # Then: scope refusal precedes graph/optimizer dispatch.
        collect_tolerance_case(material, None if mutation == "no-state" else inputs)


@pytest.mark.parametrize("tampered", (False, True), ids=("original", "spliced-freeze"))
def test_should_join_current_initial_state_when_saved_freeze_is_authenticated(
    tampered: bool,
) -> None:
    # Given: a complete current initialization plus its exact encoded freeze selection.
    material = tiny_training_material()
    inputs = tiny_training_inputs(material)
    initialization = inputs.initialization
    initial = initialization.optimizer_state
    freeze = encode_freeze_selection_json(
        material.definition.graph_configuration, inputs.freeze_selections[0]
    )
    payloads = {
        "initialization_record": initialization.initialization_record_payload,
        "initial_optimizer_state": initial.descriptor_payload,
        "initial_optimizer_state_tensorpack": initial.state_tensorpack_payload,
        "initial_neuron_reset_ledger": initial.ledger_payload,
        "apply01_freeze_selection": freeze + (b"splice" if tampered else b""),
    }
    # When: the trajectory loader joins the saved current state through the actual decoders.
    if tampered:
        with pytest.raises(CanonicalReferenceError):
            prepare_tolerance_trajectory(material, payloads, None)
    else:
        joined = prepare_tolerance_trajectory(material, payloads, None)
        # Then: every supplied byte identity and the logical freeze remain those admitted inputs.
        assert joined.freeze_selections == inputs.freeze_selections
        assert (
            joined.initialization.optimizer_state.descriptor_payload == initial.descriptor_payload
        )


def test_should_collect_graph_only_profiles_when_case_has_no_optimizer() -> None:
    # Given: a tiny graph-only 1b BF16 case without optimizer configuration.
    material = tiny_training_material("1b")
    # When: collect_tolerance_case executes the fixed graph-only A/P/F/H2 profiles.
    collected = collect_tolerance_case(material, None)
    # Then: all five profiles emit phase01 graph records bound to the case inputs.
    assert tuple(point.profile for point in collected) == ("A", "P", "F", "T", "H2")
    for point in collected:
        assert point.phase_id == "phase01"
        families = dict(point.families)
        assert tuple(families) == ("graph",)
        assert families["graph"]
        assert dict(point.input_sha256s)["configuration"] == material.configuration_digest


def test_should_refuse_collection_when_numeric_mode_or_optimizer_is_invalid() -> None:
    # Given: a case material with an unsupported numeric_mode and a training step without optimizer.
    material = tiny_training_material()
    inputs = tiny_training_inputs(material)
    step = evaluate_tolerance_trajectory(inputs, "A")[0]
    bad_mode = replace(material, numeric_mode=cast(Any, "fp64"))
    no_optimizer = replace(material, optimizer_configuration=None)
    # When: fixed-profile collectors receive the unsupported numeric mode or missing optimizer.
    # Then: both contract breaches fail closed with their named CanonicalReferenceError.
    with pytest.raises(CanonicalReferenceError, match="exact BF16 or FP32 case"):
        collect_tolerance_case(bad_mode, inputs)
    with pytest.raises(CanonicalReferenceError, match="requires its optimizer"):
        collect_training_phase(no_optimizer, "A", step)


def test_should_retain_reset_payloads_when_collected_training_phase_includes_reset() -> None:
    # Given: a tiny training step augmented with a real neuron-reset result and encoded state.
    material = tiny_training_material("1-adv")
    inputs = tiny_training_inputs(material)
    step = evaluate_tolerance_trajectory(inputs, "A")[0]
    reset = _real_reset_result(inputs, ((0, 0),))
    encoded_after = _encoded_state(
        material,
        reset.optimizer_state,
        reset.neuron_reset_generation_ledger,
        reset.neuron_reset_generation_ledger_payload,
    )
    step_with_reset = replace(step, reset=(reset, encoded_after))
    # When: collect_training_phase serializes the step containing the reset event and post-state.
    collected = collect_training_phase(material, "A", step_with_reset)
    payloads = dict(collected.payloads)
    # Then: all five reset artifacts are retained verbatim alongside the apply state payloads.
    assert payloads["reset_event"] == reset.event_payload
    assert payloads["reset_state"] == encoded_after.state_tensorpack_payload
    assert payloads["reset_descriptor"] == encoded_after.descriptor_payload
    assert payloads["reset_ledger"] == encoded_after.ledger_payload
    assert payloads["reset_parameters"] == encode_tensorpack(
        parameter_records(material.definition.graph_configuration, reset.parameter_registry)
    )
