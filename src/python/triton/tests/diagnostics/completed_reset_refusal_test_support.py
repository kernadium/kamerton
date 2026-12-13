"""Discriminating mutations of the existing authenticated completed-reset fixture."""

from __future__ import annotations

from dataclasses import replace
from typing import cast

from kamerton_canonical.configuration import plan_parameter_shapes
from kamerton_python_shared.diagnostics.raw import (
    CompletedResetBinary32Payload,
    CompletedResetBytePayload,
    CompletedResetEventSnapshot,
    CompletedResetLedgerEntrySnapshot,
    CompletedResetMomentKind,
    CompletedResetMomentSnapshot,
    CompletedResetStateSnapshot,
    CompletedResetValidationRequest,
    CompletedResetValidationRule,
    DiagnosticError,
)
from kamerton_python_shared.diagnostics.raw.completed_reset import _capture
from kamerton_python_shared.diagnostics.raw.reset_postconditions import _require_q8_moment
from kamerton_python_shared.diagnostics.raw.reset_primitives import hash_binary32, hash_bytes
from kamerton_python_shared.diagnostics.raw.reset_records import CompletedResetQ8ReplayRequest

from kamerton_triton.diagnostics import validate_completed_reset
from tests.diagnostics.completed_reset_test_support import (
    CompletedResetFixture,
    FixedMaterialReplay,
    binary32,
    completed_reset_fixture,
    fp32_bits,
)


class _ReturnedQ8Replay:
    def __init__(self, moment: CompletedResetMomentSnapshot) -> None:
        self.moment = moment

    def replay(self, request: CompletedResetQ8ReplayRequest) -> CompletedResetMomentSnapshot:
        del request
        return self.moment


def _exercise_q8_image(rule: CompletedResetValidationRule) -> None:
    fixture = completed_reset_fixture()
    descriptor = plan_parameter_shapes(fixture.request.configuration.model_configuration)[0]
    count = descriptor.shape.checked_element_count
    codes = bytes(count)
    moment = CompletedResetMomentSnapshot(
        "blockwise_q8",
        codes=CompletedResetBytePayload(codes, hash_bytes(codes)),
        scales=binary32((1.0,)),
    )
    if rule is CompletedResetValidationRule.Q8_MOMENT_REPLAY:
        replayed = replace(moment, representation_id="binary32")
    else:
        changed_codes = bytes((1, *codes[1:]))
        replayed = replace(
            moment, codes=CompletedResetBytePayload(changed_codes, hash_bytes(changed_codes))
        )
    context = _capture(replace(fixture.request, q8_replay=_ReturnedQ8Replay(replayed)))
    _require_q8_moment(
        context, descriptor, (False,) * count, (moment, moment), CompletedResetMomentKind.FIRST
    )


def _mutate_snapshot(
    rule: CompletedResetValidationRule, after: CompletedResetStateSnapshot
) -> CompletedResetStateSnapshot:
    first = after.parameters[0]
    match rule:
        case CompletedResetValidationRule.SNAPSHOT_AUTHORITY:
            after = replace(after, schema_id="foreign-snapshot")
        case CompletedResetValidationRule.SNAPSHOT_INVENTORY:
            first = replace(first, canonical_name="foreign-parameter")
        case CompletedResetValidationRule.SNAPSHOT_REPRESENTATION:
            first = replace(
                first, first_moment=replace(first.first_moment, representation_id="foreign")
            )
        case CompletedResetValidationRule.SNAPSHOT_PAYLOAD:
            first = replace(first, parameter=replace(first.parameter, sha256="0" * 64))
        case CompletedResetValidationRule.SNAPSHOT_FINITE_DOMAIN:
            first = replace(
                first, parameter=binary32((float("nan"), *[0.0] * (len(first.parameter.bits) - 1)))
            )
        case CompletedResetValidationRule.LEDGER_DOMAIN:
            after = replace(
                after,
                ledger=replace(
                    after.ledger, entries=(CompletedResetLedgerEntrySnapshot(-1, 1, 1),)
                ),
            )
        case CompletedResetValidationRule.UNTOUCHED_PARAMETER:
            bits = (fp32_bits(99.0), *first.parameter.bits[1:])
            first = replace(
                first, parameter=CompletedResetBinary32Payload(bits, hash_binary32(bits))
            )
        case _:
            raise AssertionError(f"no snapshot mutation for {rule}")
    return replace(after, parameters=(first, *after.parameters[1:]))


def _mutate_event(
    rule: CompletedResetValidationRule, event: CompletedResetEventSnapshot
) -> CompletedResetEventSnapshot:
    match rule:
        case CompletedResetValidationRule.EVENT_PLAN_BINDING:
            event = replace(event, policy_identity_sha256="7" * 64)
        case CompletedResetValidationRule.EVENT_GENERATION_BINDING:
            event = replace(event, pre_parameter_generation_id=event.post_parameter_generation_id)
        case CompletedResetValidationRule.EVENT_SLICE_INVENTORY:
            event = replace(
                event, selected_slices=(replace(event.selected_slices[0], intermediate_index=0),)
            )
        case CompletedResetValidationRule.EVENT_SLICE_DIGEST:
            event = replace(
                event,
                selected_slices=(
                    replace(event.selected_slices[0], up_projection_row_sha256="invalid"),
                ),
            )
        case CompletedResetValidationRule.EVENT_COHORT_BINDING:
            event = replace(
                event, selected_slices=(replace(event.selected_slices[0], update_cohort_ordinal=0),)
            )
        case _:
            raise AssertionError(f"no event mutation for {rule}")
    return event


def _mutate_reset_images(
    rule: CompletedResetValidationRule, fixture: CompletedResetFixture
) -> CompletedResetStateSnapshot:
    after = fixture.after
    plan = plan_parameter_shapes(fixture.request.configuration.model_configuration)
    selected_index = next(
        index for index, item in enumerate(plan) if item.graph_role == "block_up_projection_weight"
    )
    selected_parameter = after.parameters[selected_index]
    selected_offset = plan[selected_index].shape.dimensions[1]
    match rule:
        case CompletedResetValidationRule.LEDGER_ADVANCE:
            after = replace(after, ledger=replace(after.ledger, entries=()))
        case CompletedResetValidationRule.SELECTED_PARAMETER_MATERIAL:
            bits = list(selected_parameter.parameter.bits)
            bits[selected_offset] = fp32_bits(99.0)
            selected_parameter = replace(
                selected_parameter,
                parameter=CompletedResetBinary32Payload(tuple(bits), hash_binary32(tuple(bits))),
            )
            after = replace(
                after,
                parameters=(
                    *after.parameters[:selected_index],
                    selected_parameter,
                    *after.parameters[selected_index + 1 :],
                ),
            )
        case CompletedResetValidationRule.BINARY32_MOMENT_IMAGE:
            payload = selected_parameter.first_moment.binary32
            assert payload is not None
            bits = list(payload.bits)
            bits[selected_offset] = fp32_bits(0.25)
            selected_parameter = replace(
                selected_parameter,
                first_moment=replace(
                    selected_parameter.first_moment,
                    binary32=CompletedResetBinary32Payload(tuple(bits), hash_binary32(tuple(bits))),
                ),
            )
            after = replace(
                after,
                parameters=(
                    *after.parameters[:selected_index],
                    selected_parameter,
                    *after.parameters[selected_index + 1 :],
                ),
            )
        case CompletedResetValidationRule.COHORT_INVENTORY:
            after = replace(
                after, cohorts=replace(after.cohorts, update_count=after.cohorts.update_count + 1)
            )
        case CompletedResetValidationRule.COHORT_VALUES:
            payload = after.cohorts.first_beta_product
            cohort_bits = (fp32_bits(0.25), *payload.bits[1:])
            after = replace(
                after,
                cohorts=replace(
                    after.cohorts,
                    first_beta_product=CompletedResetBinary32Payload(
                        cohort_bits, hash_binary32(cohort_bits)
                    ),
                ),
            )
        case _:
            raise AssertionError(f"no reset image mutation for {rule}")
    return after


def _mutated_request(rule: CompletedResetValidationRule) -> CompletedResetValidationRequest:
    fixture = completed_reset_fixture()
    request = fixture.request
    if rule is CompletedResetValidationRule.INPUT_AUTHENTICATION:
        return cast(CompletedResetValidationRequest, object())
    if rule is CompletedResetValidationRule.EVENT_ACTION_IDENTITY:
        return replace(request, expected_action_identity_sha256="7" * 64)
    if rule is CompletedResetValidationRule.MATERIAL_REPLAY:
        return replace(request, material_replay=FixedMaterialReplay(()))
    if rule in (
        CompletedResetValidationRule.SNAPSHOT_AUTHORITY,
        CompletedResetValidationRule.SNAPSHOT_INVENTORY,
        CompletedResetValidationRule.SNAPSHOT_REPRESENTATION,
        CompletedResetValidationRule.SNAPSHOT_PAYLOAD,
        CompletedResetValidationRule.SNAPSHOT_FINITE_DOMAIN,
        CompletedResetValidationRule.LEDGER_DOMAIN,
        CompletedResetValidationRule.UNTOUCHED_PARAMETER,
    ):
        after = _mutate_snapshot(rule, fixture.after)
    elif rule in (
        CompletedResetValidationRule.EVENT_PLAN_BINDING,
        CompletedResetValidationRule.EVENT_GENERATION_BINDING,
        CompletedResetValidationRule.EVENT_SLICE_INVENTORY,
        CompletedResetValidationRule.EVENT_SLICE_DIGEST,
        CompletedResetValidationRule.EVENT_COHORT_BINDING,
    ):
        event = fixture.after.last_reset_event
        assert event is not None
        after = replace(fixture.after, last_reset_event=_mutate_event(rule, event))
    else:
        after = _mutate_reset_images(rule, fixture)
    return fixture.with_after(after).request


def completed_reset_refusal(rule: CompletedResetValidationRule) -> DiagnosticError:
    """Exercise an actual native law; never manufacture a verdict or diagnostic error."""

    try:
        if rule in (
            CompletedResetValidationRule.Q8_MOMENT_REPLAY,
            CompletedResetValidationRule.Q8_MOMENT_IMAGE,
        ):
            _exercise_q8_image(rule)
        else:
            validate_completed_reset(_mutated_request(rule))
    except DiagnosticError as error:
        return error
    raise AssertionError(f"the {rule} mutation did not fire its native refusal")
