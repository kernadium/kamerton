"""Independent closed-form answers and complete four-step freeze/resume controls."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from witnesses.pytorch_lifecycle.lifecycle_test_support import context, registry
from witnesses.pytorch_lifecycle.pytorch_lifecycle_codec import Q8Moment, decode_moment
from witnesses.pytorch_lifecycle.pytorch_lifecycle_optimizer import apply_lifecycle_step
from witnesses.pytorch_lifecycle.pytorch_lifecycle_records import records_digest
from witnesses.pytorch_lifecycle.pytorch_lifecycle_state import fresh_state, parameter_cohorts

# Closed-form dyadic answers for the literal half/quarter-beta input configuration.
_FIRST = 0.5
_SECOND = 0.75
_PRODUCTS = (0.5, 0.25, 0.125, 0.0625)
_INITIAL_PARAMETER = 2.0
_SMALL_INTERMEDIATE_OWNER = 5
_FOUR_APPLIES = 4
_TWO_APPLIES = 2


@pytest.fixture(autouse=True)
def bounded_cpu_threads() -> None:
    torch.set_num_threads(1)


class WhenTheSpecifiedHighPrecisionStoresDriveTheUpdate:
    def should_match_closed_form_parameter_moment_and_age_answers(self) -> None:
        # Given: exactly representable beta/lr/decay/epsilon and constant parameter/gradient inputs
        configuration = context()
        original = fresh_state(configuration, registry(configuration, 2.0))

        # When: one complete independent apply evaluates binary64 between named stores
        result = apply_lifecycle_step(configuration, original, registry(configuration, 1.0))

        # Then: m=1/2, v=3/4, correction gives unit direction before epsilon, and p=263/144
        for parameter in result.state.parameters:
            expected = 17 / 9 if parameter.name.endswith(".bias") else 263 / 144
            assert np.all(parameter.array() == np.float32(expected))
        assert all(
            bool((decode_moment(value) == _FIRST).all()) for value in result.state.first_moments
        )
        assert all(
            bool((decode_moment(value) == _SECOND).all()) for value in result.state.second_moments
        )
        assert np.all(result.state.first_products.array() == _PRODUCTS[0])
        assert np.all(result.state.second_products.array() == _PRODUCTS[1])
        assert result.state.update_count == 1
        assert result.before_identity == original.identity
        assert result.state.identity != original.identity

    def should_use_new_logical_moments_before_not_after_same_step_q8_encoding(self) -> None:
        # Given: a negative absmax gradient whose signed codec endpoint is intentionally asymmetric
        configuration = context(hybrid=True, width=64, intermediate=64)
        original = fresh_state(configuration, registry(configuration, 2.0))

        # When: fp32 logical moments feed correction and only committed state receives Q8 encoding
        result = apply_lifecycle_step(configuration, original, registry(configuration, -1.0))

        # Then: the parameter uses exact new m=-1/2 rather than the lossy decoded code-zero moment
        assert np.all(result.state.parameters[0].array() == np.float32(295 / 144))
        first = result.state.first_moments[0]
        assert isinstance(first, Q8Moment)
        assert first.codes.payload == bytes(4096)
        assert bool((decode_moment(first) > -_FIRST).all())

    @pytest.mark.parametrize("bias", (False, True), ids=("no_bias", "bias"))
    def should_cover_every_parameter_element_and_exact_cohort_partition(self, bias: bool) -> None:
        # Given: both output-bias graph configurations
        configuration = context()
        configuration = replace(configuration, model=replace(configuration.model, output_bias=bias))
        state = fresh_state(configuration, registry(configuration, 2.0))

        # When: independent row/vector/column owners are derived for every tensor
        ownership = tuple(
            parameter_cohorts(configuration, value.name) for value in state.parameters
        )

        # Then: each element owns exactly one legal ordinal and the entire C range is represented
        assert all(
            tuple(owner.shape) == value.shape
            for owner, value in zip(ownership, state.parameters, strict=True)
        )
        assert set(torch.cat(tuple(owner.reshape(-1) for owner in ownership)).tolist()) == set(
            range(configuration.cohort_count)
        )
        assert (
            parameter_cohorts(configuration, "blocks.00000000.up_projection.weight")[1, 0]
            == _SMALL_INTERMEDIATE_OWNER
        )
        assert (
            parameter_cohorts(configuration, "blocks.00000000.down_projection.weight")[0, 1]
            == _SMALL_INTERMEDIATE_OWNER
        )


class WhenFourAppliesFreezeAndResumeCompleteCohorts:
    @pytest.mark.parametrize("hybrid", (False, True), ids=("fp32", "hybrid"))
    def should_resume_retained_age_and_preserve_fully_frozen_blocks(self, hybrid: bool) -> None:
        # Given: warm state and four adjacent intermediate cohorts owning a complete up/gate block
        configuration = context(hybrid=hybrid, width=64, intermediate=64)
        inputs = registry(configuration, 2.0)
        gradients = registry(configuration, 1.0)
        initial = fresh_state(configuration, inputs)
        first = apply_lifecycle_step(configuration, initial, gradients).state
        frozen = tuple(range(128, 132))

        # When: apply two freezes them, apply three resumes, and apply four continues
        second = apply_lifecycle_step(configuration, first, gradients, frozen).state
        third = apply_lifecycle_step(configuration, second, gradients).state
        fourth = apply_lifecycle_step(configuration, third, gradients).state

        # Then: frozen product/parameters/state do not age, resume has no catch-up, root counts all
        assert second.first_products.array()[128] == _PRODUCTS[0]
        assert third.first_products.array()[128] == _PRODUCTS[1]
        assert fourth.first_products.array()[128] == _PRODUCTS[2]
        assert fourth.first_products.array()[127] == _PRODUCTS[3]
        assert fourth.update_count == _FOUR_APPLIES
        for before, after in zip(first.parameters, second.parameters, strict=True):
            mask = parameter_cohorts(configuration, before.name)
            selected = np.isin(mask.numpy(), frozen)
            assert before.array()[selected].tobytes() == after.array()[selected].tobytes()
        if hybrid:
            before_moment, after_moment = first.first_moments[2], second.first_moments[2]
            assert isinstance(before_moment, Q8Moment) and isinstance(after_moment, Q8Moment)
            assert before_moment.codes.payload[:256] == after_moment.codes.payload[:256]
            assert before_moment.scales.payload[:4] == after_moment.scales.payload[:4]
        assert all(np.all(value == _INITIAL_PARAMETER) for value in inputs.values())

    def should_advance_only_the_receipt_when_all_cohorts_are_frozen(self) -> None:
        # Given: nonzero stored Hybrid state and an all-cohort freeze
        configuration = context(hybrid=True, width=64, intermediate=64)
        first = apply_lifecycle_step(
            configuration,
            fresh_state(configuration, registry(configuration, 2.0)),
            registry(configuration, -1.0),
        ).state
        frozen = tuple(range(configuration.cohort_count))

        # When: the next apply commits without active owners
        second = apply_lifecycle_step(
            configuration, first, registry(configuration, 0.0), frozen
        ).state

        # Then: every numeric payload is byte-identical except the one exact root receipt
        assert tuple(value.payload for value in first.records[:-1]) == tuple(
            value.payload for value in second.records[:-1]
        )
        assert second.update_count == _TWO_APPLIES

    def should_ignore_the_root_count_as_a_bias_correction_authority(self) -> None:
        # Given: identical numeric state with two distinct valid uint64 receipts
        configuration = context()
        state = fresh_state(configuration, registry(configuration, 2.0))
        altered = replace(state, update_count=100)

        # When: both independent updates use only the same cohort product entries
        left = apply_lifecycle_step(configuration, state, registry(configuration, 1.0)).state
        right = apply_lifecycle_step(configuration, altered, registry(configuration, 1.0)).state

        # Then: all parameter/moment/product bytes agree while receipts differ
        assert records_digest(left.records[:-1]) == records_digest(right.records[:-1])
        assert (left.update_count, right.update_count) == (1, 101)

    @pytest.mark.parametrize(
        "fault",
        ("overflow", "partial", "duplicate", "missing_gradient"),
        ids=("overflow", "partial", "duplicate", "missing"),
    )
    def should_refuse_atomically_before_publishing_an_incomplete_apply(self, fault: str) -> None:
        # Given: one immutable complete state and an adjacent receipt/selection/gradient defect
        configuration = context()
        state = fresh_state(configuration, registry(configuration, 2.0))
        gradients = registry(configuration, 1.0)
        frozen: tuple[int, ...] = ()
        if fault == "overflow":
            state = replace(state, update_count=(1 << 64) - 1)
        elif fault == "partial":
            frozen = (configuration.cohort_count,)
        elif fault == "duplicate":
            frozen = (1, 1)
        else:
            gradients.pop("input_projection.weight")
        identity = state.identity

        # When: private apply admission checks the exact complete input
        # Then: no result escapes and no original payload mutates
        with pytest.raises(ValueError):
            apply_lifecycle_step(configuration, state, gradients, frozen)
        assert state.identity == identity
