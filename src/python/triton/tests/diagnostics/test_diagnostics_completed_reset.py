"""Given/When/Then tests for exact read-only completed-reset validation."""

from __future__ import annotations

import hashlib
from dataclasses import replace

import pytest
from kamerton_canonical.configuration import plan_parameter_shapes
from kamerton_python_shared.diagnostics.raw import (
    CompletedResetBinary32Payload,
    CompletedResetBytePayload,
    CompletedResetMomentKind,
    CompletedResetMomentSnapshot,
    CompletedResetValidationRequest,
    CompletedResetValidationRule,
    DiagnosticError,
)
from kamerton_python_shared.diagnostics.raw.completed_reset import _capture
from kamerton_python_shared.diagnostics.raw.reset_postconditions import _require_q8_moment
from kamerton_python_shared.diagnostics.raw.reset_primitives import hash_binary32
from kamerton_python_shared.diagnostics.raw.reset_records import CompletedResetQ8ReplayRequest
from kamerton_python_test_support.reset_evidence import (
    RepeatableCompletedResetControls,
)

from kamerton_triton.diagnostics import validate_completed_reset
from tests.diagnostics.completed_reset_refusal_test_support import completed_reset_refusal
from tests.diagnostics.completed_reset_test_support import (
    ACTION_IDENTITY,
    POST_GENERATION,
    PRE_GENERATION,
    completed_reset_fixture,
    fp32_bits,
)

_EXPECTED_MUTATION_MESSAGES = {
    CompletedResetValidationRule.INPUT_AUTHENTICATION: (
        "diagnostics.validate_completed_reset requires an exact request"
    ),
    CompletedResetValidationRule.SNAPSHOT_AUTHORITY: (
        "the post-reset snapshot authority or parameter inventory is inconsistent"
    ),
    CompletedResetValidationRule.SNAPSHOT_INVENTORY: (
        "the post-reset snapshot inventory disagrees with the graph plan"
    ),
    CompletedResetValidationRule.SNAPSHOT_REPRESENTATION: (
        "the post-reset optimizer moment representation is not admitted"
    ),
    CompletedResetValidationRule.SNAPSHOT_PAYLOAD: (
        "the post-reset parameter binary32 fields and canonical payload digest disagree"
    ),
    CompletedResetValidationRule.SNAPSHOT_FINITE_DOMAIN: (
        "completed-reset parameter payload is outside its finite domain"
    ),
    CompletedResetValidationRule.LEDGER_DOMAIN: (
        "the post-reset reset ledger extent or domain is invalid"
    ),
    CompletedResetValidationRule.EVENT_ACTION_IDENTITY: (
        "reset event does not bind the trusted action identity"
    ),
    CompletedResetValidationRule.EVENT_PLAN_BINDING: (
        "reset event does not bind the plan, policy, seed, or optimizer"
    ),
    CompletedResetValidationRule.EVENT_GENERATION_BINDING: (
        "completed reset must change the authenticated parameter generation"
    ),
    CompletedResetValidationRule.EVENT_SLICE_INVENTORY: (
        "reset event slice inventory disagrees with the advisory plan"
    ),
    CompletedResetValidationRule.EVENT_SLICE_DIGEST: (
        "reset event slice digests are not lowercase SHA-256 values"
    ),
    CompletedResetValidationRule.LEDGER_ADVANCE: (
        "post-reset generation ledger is not the exact selected advance"
    ),
    CompletedResetValidationRule.EVENT_COHORT_BINDING: (
        "reset event slice does not bind its cohort or reset generation"
    ),
    CompletedResetValidationRule.MATERIAL_REPLAY: (
        "reset-material replay returned the wrong slice inventory"
    ),
    CompletedResetValidationRule.UNTOUCHED_PARAMETER: (
        "an unselected parameter element changed during reset"
    ),
    CompletedResetValidationRule.SELECTED_PARAMETER_MATERIAL: (
        "post-reset parameter slice differs from deterministic material"
    ),
    CompletedResetValidationRule.BINARY32_MOMENT_IMAGE: (
        "binary32 optimizer moments do not match the exact reset image"
    ),
    CompletedResetValidationRule.Q8_MOMENT_REPLAY: (
        "q8 optimizer replay returned the wrong representation"
    ),
    CompletedResetValidationRule.Q8_MOMENT_IMAGE: (
        "q8 optimizer codes and scales differ from the exact reset image"
    ),
    CompletedResetValidationRule.COHORT_INVENTORY: (
        "reset changed the cohort inventory or independent update receipt"
    ),
    CompletedResetValidationRule.COHORT_VALUES: (
        "selected cohort products were not reset to one or untouched cohorts re-aged"
    ),
}


class WhenEachCompletedResetLawHasOneDiscriminatingMutation:
    @pytest.mark.parametrize(
        "rule",
        (
            pytest.param(
                CompletedResetValidationRule.INPUT_AUTHENTICATION, id="input_authentication"
            ),
            pytest.param(CompletedResetValidationRule.SNAPSHOT_AUTHORITY, id="snapshot_authority"),
            pytest.param(CompletedResetValidationRule.SNAPSHOT_INVENTORY, id="snapshot_inventory"),
            pytest.param(
                CompletedResetValidationRule.SNAPSHOT_REPRESENTATION, id="snapshot_representation"
            ),
            pytest.param(CompletedResetValidationRule.SNAPSHOT_PAYLOAD, id="snapshot_payload"),
            pytest.param(
                CompletedResetValidationRule.SNAPSHOT_FINITE_DOMAIN, id="snapshot_finite_domain"
            ),
            pytest.param(CompletedResetValidationRule.LEDGER_DOMAIN, id="ledger_domain"),
            pytest.param(
                CompletedResetValidationRule.EVENT_ACTION_IDENTITY, id="event_action_identity"
            ),
            pytest.param(CompletedResetValidationRule.EVENT_PLAN_BINDING, id="event_plan_binding"),
            pytest.param(
                CompletedResetValidationRule.EVENT_GENERATION_BINDING, id="event_generation_binding"
            ),
            pytest.param(
                CompletedResetValidationRule.EVENT_SLICE_INVENTORY, id="event_slice_inventory"
            ),
            pytest.param(CompletedResetValidationRule.EVENT_SLICE_DIGEST, id="event_slice_digest"),
            pytest.param(CompletedResetValidationRule.LEDGER_ADVANCE, id="ledger_advance"),
            pytest.param(
                CompletedResetValidationRule.EVENT_COHORT_BINDING, id="event_cohort_binding"
            ),
            pytest.param(CompletedResetValidationRule.MATERIAL_REPLAY, id="material_replay"),
            pytest.param(
                CompletedResetValidationRule.UNTOUCHED_PARAMETER, id="untouched_parameter"
            ),
            pytest.param(
                CompletedResetValidationRule.SELECTED_PARAMETER_MATERIAL,
                id="selected_parameter_material",
            ),
            pytest.param(
                CompletedResetValidationRule.BINARY32_MOMENT_IMAGE, id="binary32_moment_image"
            ),
            pytest.param(CompletedResetValidationRule.Q8_MOMENT_REPLAY, id="q8_moment_replay"),
            pytest.param(CompletedResetValidationRule.Q8_MOMENT_IMAGE, id="q8_moment_image"),
            pytest.param(CompletedResetValidationRule.COHORT_INVENTORY, id="cohort_inventory"),
            pytest.param(CompletedResetValidationRule.COHORT_VALUES, id="cohort_values"),
        ),
    )
    def should_refuse_the_actual_mutation_with_its_registered_rule(
        self, rule: CompletedResetValidationRule
    ) -> None:
        # Given: one authenticated structural fixture with one law-specific mutation.
        # When: native validation reaches the mutated law (or its native Q8 replay boundary).
        error = completed_reset_refusal(rule)
        # Then: all twenty-two rules fire, rather than merely being listed as enum values.
        assert error.completed_reset_rule is rule
        assert error.error_id == rule.value
        assert str(error) == _EXPECTED_MUTATION_MESSAGES[rule]


class _FixedQ8Replay:
    def __init__(self, result: CompletedResetMomentSnapshot) -> None:
        self.result = result

    def replay(self, request: CompletedResetQ8ReplayRequest) -> CompletedResetMomentSnapshot:
        del request
        return self.result


def _check_replayed_scale(bits: tuple[int, ...]) -> None:
    fixture = completed_reset_fixture()
    descriptor = plan_parameter_shapes(fixture.request.configuration.model_configuration)[0]
    codes = bytes(descriptor.shape.checked_element_count)
    scales = CompletedResetBinary32Payload(
        bits,
        hashlib.sha256(
            b"".join(
                value.to_bytes(4, "little", signed=True)
                for value in bits
                if -(1 << 31) <= value < (1 << 31)
            )
        ).hexdigest(),
    )
    moment = CompletedResetMomentSnapshot(
        "blockwise_q8",
        codes=CompletedResetBytePayload(codes, hashlib.sha256(codes).hexdigest()),
        scales=scales,
    )
    context = _capture(replace(fixture.request, q8_replay=_FixedQ8Replay(moment)))
    _require_q8_moment(
        context,
        descriptor,
        (False,) * len(codes),
        (moment, moment),
        CompletedResetMomentKind.FIRST,
    )


class WhenReplayedQ8ScalesUseInvalidBinary32Carriers:
    @pytest.mark.parametrize(
        "carrier",
        (
            pytest.param(True, id="true-carrier"),
            pytest.param(False, id="false-carrier"),
            pytest.param(1 << 31, id="above-int32"),
            pytest.param(-(1 << 31) - 1, id="below-int32"),
        ),
    )
    def should_refuse_with_q8_replay_rule_when_the_int32_carrier_is_invalid(
        self, carrier: int
    ) -> None:
        # Given: an otherwise complete Q8 replay whose scale is a boolean or outside signed int32.
        # When: Q8 replay payload authentication checks the carrier before image comparison.
        with pytest.raises(DiagnosticError) as caught:
            _check_replayed_scale((carrier,))
        # Then: the Q8 replay law refuses every invalid int32 carrier.
        assert caught.value.completed_reset_rule is CompletedResetValidationRule.Q8_MOMENT_REPLAY
        assert (
            str(caught.value)
            == "the replayed q8 scale binary32 fields and canonical payload digest disagree"
        )


class WhenACompletedResetIsValidated(
    RepeatableCompletedResetControls[CompletedResetValidationRequest]
):
    _completed_reset_fixture = staticmethod(completed_reset_fixture)
    _completed_reset_validator = staticmethod(validate_completed_reset)
    _expected_reset_receipt = (PRE_GENERATION, POST_GENERATION, 1)

    def should_refuse_without_mutating_sources_when_an_unselected_parameter_changes(self) -> None:
        # Given: a valid reset plus one changed element outside every selected row/column
        fixture = completed_reset_fixture()
        entry = fixture.after.parameters[0]
        changed_bits = (fp32_bits(99.0), *entry.parameter.bits[1:])
        changed_payload = replace(
            entry.parameter,
            bits=changed_bits,
            sha256=hash_binary32(changed_bits),
        )
        parameters = (replace(entry, parameter=changed_payload), *fixture.after.parameters[1:])
        forged = fixture.with_after(replace(fixture.after, parameters=parameters))

        # When: exact untouched-bit validation observes the forged snapshot
        with pytest.raises(DiagnosticError) as caught:
            validate_completed_reset(forged.request)

        # Then: the stable refusal identifies the law and the original remains reusable
        assert caught.value.completed_reset_rule is CompletedResetValidationRule.UNTOUCHED_PARAMETER
        assert validate_completed_reset(fixture.request).validated_selection_count == 1

    def should_refuse_event_when_generation_does_not_change(self) -> None:
        # Given: a self-consistent payload object claiming an unchanged parameter generation
        fixture = completed_reset_fixture()
        event = fixture.after.last_reset_event
        assert event is not None
        forged_event = replace(event, post_parameter_generation_id=PRE_GENERATION)
        forged = fixture.with_after(replace(fixture.after, last_reset_event=forged_event))

        # When: validation authenticates the direct generation transition invariant
        with pytest.raises(DiagnosticError) as caught:
            validate_completed_reset(forged.request)

        # Then: equality maps to the exact typed refusal independent of replay
        assert (
            caught.value.completed_reset_rule
            is CompletedResetValidationRule.EVENT_GENERATION_BINDING
        )

    def should_refuse_action_identity_when_trusted_binding_differs(self) -> None:
        # Given: valid immutable state paired with another trusted action identity
        fixture = completed_reset_fixture()
        request = replace(fixture.request, expected_action_identity_sha256="7" * 64)

        # When: event action binding is checked before material replay
        with pytest.raises(DiagnosticError) as caught:
            validate_completed_reset(request)

        # Then: the event cannot relabel itself as the trusted action
        assert request.expected_action_identity_sha256 != ACTION_IDENTITY
        assert (
            caught.value.completed_reset_rule is CompletedResetValidationRule.EVENT_ACTION_IDENTITY
        )
