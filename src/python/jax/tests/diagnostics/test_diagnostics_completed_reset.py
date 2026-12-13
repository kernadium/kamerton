"""Given/When/Then tests for read-only completed-reset validation."""

from __future__ import annotations

from dataclasses import replace

import pytest
from kamerton_python_shared.diagnostics.raw import (
    CompletedResetValidationRule,
    DiagnosticError,
)
from kamerton_python_test_support.reset_evidence import (
    RepeatableCompletedResetControls,
)

from diagnostics.completed_reset_q8_test_support import hybrid_completed_reset_fixture
from diagnostics.completed_reset_test_support import (
    ACTION_IDENTITY,
    POST_GENERATION,
    PRE_GENERATION,
    FixedMaterialReplay,
    binary32,
    completed_reset_fixture,
    fp32_bits,
    payload_from_bits,
)
from kamerton_jax.diagnostics import (
    validate_completed_reset,
)


class WhenACompletedResetIsValidated(RepeatableCompletedResetControls):
    _completed_reset_fixture = staticmethod(completed_reset_fixture)
    _completed_reset_validator = staticmethod(validate_completed_reset)
    _expected_reset_receipt = (PRE_GENERATION, POST_GENERATION, 1)

    def should_refuse_without_mutating_sources_when_an_unselected_parameter_changes(self) -> None:
        # Given: one changed input-projection element outside every selected reset slice
        fixture = completed_reset_fixture()
        entry = fixture.after.parameters[0]
        changed_bits = (fp32_bits(99.0), *entry.parameter.bits[1:])
        changed = replace(entry, parameter=payload_from_bits(changed_bits))
        after = replace(
            fixture.after,
            parameters=(changed, *fixture.after.parameters[1:]),
        )
        forged = fixture.with_after(after)

        # When: exact untouched-bit validation observes the forged snapshot
        with pytest.raises(DiagnosticError) as caught:
            validate_completed_reset(forged.request)

        # Then: the refusal is stable and the original authorities still validate
        assert caught.value.completed_reset_rule is CompletedResetValidationRule.UNTOUCHED_PARAMETER
        assert validate_completed_reset(fixture.request).validated_selection_count == 1

    def should_refuse_when_event_generation_does_not_advance(self) -> None:
        # Given: an otherwise complete event that claims one unchanged generation
        fixture = completed_reset_fixture()
        event = fixture.after.last_reset_event
        assert event is not None
        after = replace(
            fixture.after,
            last_reset_event=replace(event, post_parameter_generation_id=PRE_GENERATION),
        )

        # When: event generation bindings are authenticated
        with pytest.raises(DiagnosticError) as caught:
            validate_completed_reset(fixture.with_after(after).request)

        # Then: a reset cannot publish without one fresh parameter generation
        assert caught.value.completed_reset_rule is (
            CompletedResetValidationRule.EVENT_GENERATION_BINDING
        )

    def should_refuse_when_trusted_action_identity_differs(self) -> None:
        # Given: valid read-only evidence paired with another trusted action identity
        fixture = completed_reset_fixture()
        request = replace(fixture.request, expected_action_identity_sha256="7" * 64)

        # When: validation compares external authority with the retained event
        with pytest.raises(DiagnosticError) as caught:
            validate_completed_reset(request)

        # Then: the event cannot relabel its own action authority
        assert request.expected_action_identity_sha256 != ACTION_IDENTITY
        assert (
            caught.value.completed_reset_rule is CompletedResetValidationRule.EVENT_ACTION_IDENTITY
        )

    def should_refuse_when_replayed_payload_does_not_bind_event_digest(self) -> None:
        # Given: self-consistent replay bytes whose separate claimed event digest is stale
        fixture = completed_reset_fixture()
        replay = fixture.request.material_replay
        assert type(replay) is FixedMaterialReplay
        item = replay.material[0]
        changed = replace(item, up_projection_row=binary32((91.0, 92.0)))
        request = replace(
            fixture.request,
            material_replay=FixedMaterialReplay((changed,)),
        )

        # When: deterministic material is rebound to the completed event
        with pytest.raises(DiagnosticError) as caught:
            validate_completed_reset(request)

        # Then: payload identity, not a detached label, controls acceptance
        assert caught.value.completed_reset_rule is CompletedResetValidationRule.MATERIAL_REPLAY

    def should_refuse_when_selected_binary32_moment_is_not_zero(self) -> None:
        # Given: one selected up-projection moment element retaining its prior value
        fixture = completed_reset_fixture()
        entry = fixture.after.parameters[2]
        first = entry.first_moment.binary32
        assert first is not None
        changed_bits = (*first.bits[:2], fp32_bits(0.25), *first.bits[3:])
        changed_moment = replace(entry.first_moment, binary32=payload_from_bits(changed_bits))
        changed_entry = replace(entry, first_moment=changed_moment)
        parameters = list(fixture.after.parameters)
        parameters[2] = changed_entry
        forged = fixture.with_after(replace(fixture.after, parameters=tuple(parameters)))

        # When: the complete logical moment image is checked
        with pytest.raises(DiagnosticError) as caught:
            validate_completed_reset(forged.request)

        # Then: a weights-only reset is refused without consuming the valid evidence
        assert caught.value.completed_reset_rule is (
            CompletedResetValidationRule.BINARY32_MOMENT_IMAGE
        )
        assert (
            validate_completed_reset(fixture.request).post_parameter_generation_id
            == POST_GENERATION
        )

    def should_refuse_when_post_ledger_does_not_advance_selected_coordinate(self) -> None:
        # Given: a post snapshot whose typed ledger omits the selected coordinate
        fixture = completed_reset_fixture()
        ledger = replace(fixture.after.ledger, entries=())
        forged = fixture.with_after(replace(fixture.after, ledger=ledger))

        # When: the selected coordinate is compared with its prior committed count
        with pytest.raises(DiagnosticError) as caught:
            validate_completed_reset(forged.request)

        # Then: skipped or missing PRNG reset generations are refused
        assert caught.value.completed_reset_rule is CompletedResetValidationRule.LEDGER_ADVANCE

    def should_refuse_when_selected_cohort_products_are_not_reset_to_one(self) -> None:
        # Given: selected cohort products left at their pre-reset binary32 value
        fixture = completed_reset_fixture()
        products = binary32((0.5,) * len(fixture.after.cohorts.first_beta_product.bits))
        cohorts = replace(
            fixture.after.cohorts,
            first_beta_product=products,
            second_beta_product=products,
        )
        forged = fixture.with_after(replace(fixture.after, cohorts=cohorts))

        # When: OPT-AGE-001 postconditions inspect every cohort product bit
        with pytest.raises(DiagnosticError) as caught:
            validate_completed_reset(forged.request)

        # Then: selected cohorts cannot retain mature bias-correction age
        assert caught.value.completed_reset_rule is CompletedResetValidationRule.COHORT_VALUES

    def should_consume_one_complete_q8_replay_when_hybrid_images_match(self) -> None:
        # Given: three 4096-element q8 matrices with one complete intermediate reset
        fixture, replay = hybrid_completed_reset_fixture()

        # When: validation independently replays each first and second moment image
        result = validate_completed_reset(fixture.request)

        # Then: all six parameter-moment images bind one successful transaction
        assert result.validated_selection_count == 1
        assert len(replay.calls) == 6
        assert len(set(replay.calls)) == 6
