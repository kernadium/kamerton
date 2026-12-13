"""Independent canonical digest proofs for the wide two-block optimizer fixtures."""

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pytest
from numpy.typing import NDArray

from kamerton_canonical.configuration import (
    ModelConfiguration,
    OptimizerConfiguration,
    OptimizerVariant,
    OptimizerVariantPayload,
    plan_parameter_shapes,
)
from kamerton_canonical.engine import (
    GradientRegistry,
    initialize_parameters,
    parameter_fingerprint,
    parameter_specs,
)
from kamerton_canonical.optimizer.cohorts import ALL_COHORTS_ACTIVE, FreezeSelection
from kamerton_canonical.optimizer.state_persistence.state_records import optimizer_state_records
from kamerton_canonical.optimizer.update.core import (
    AdamW32Payload,
    OptimizerState,
    OptimizerStepRequest,
    UpdateCohortAgeState,
)
from kamerton_canonical.optimizer.update.transaction_generation import OptimizerOnlyContext
from kamerton_canonical.runner.optimizer_composition.optimizer_composition import (
    apply_step,
    create_state,
)
from kamerton_canonical.tensorpack import encode_tensorpack
from tests.configuration.configuration_authority_support import (
    authenticated_initialization_input,
)

type FloatTensor = NDArray[np.float32]

_WIDE_MODEL = ModelConfiguration(
    input_width=64,
    model_width=64,
    intermediate_width=65,
    block_count=2,
    output_width=3,
    rms_epsilon=1.0e-6,
    output_bias=True,
)
_WIDE_PLAN = plan_parameter_shapes(_WIDE_MODEL)
_WIDE_FREEZE = FreezeSelection(update_cohort_ordinals=("1", "64", "133", "200"))
_FIRST_PATTERN: tuple[float, ...] = (
    0.5,
    -0.25,
    0.125,
    -0.0625,
    0.75,
    -1.0,
    0.03125,
    -0.015625,
    0.0,
    -0.0,
    0.3,
    -0.7,
    1.0e-4,
    -1.0e-4,
    0.9,
    -0.9,
)
_SEED_WIDE_STEPS = 23
_SEED_RESET_COHORT = 29
_RESET_INTERMEDIATE_INDEX = 3


@dataclass(frozen=True, slots=True)
class _WideExpectedDigests:
    variant: OptimizerVariant
    init_parameter_fp: str
    init_state_tp: str
    step1_parameter_fp: str
    step1_state_tp: str
    step2_parameter_fp: str
    step2_state_tp: str


_WIDE_CASES: tuple[_WideExpectedDigests, ...] = (
    _WideExpectedDigests(
        variant="adamw32",
        init_parameter_fp="703d4d792e47a29de0c7e67c28476095baaf692ee0bc3ba70152acd82773868a",
        init_state_tp="51da2f1e3955a508c6680c185241ef4b565ddfa33efb4c134310204ef8cd79fe",
        step1_parameter_fp="2462fb7a69b86ed0378e355d3736f971bacd34edae2ab783f33c7754e7fd8c0a",
        step1_state_tp="e62156a38d7b5e20673ae6d628a4d9d91fb7b310f570dc6ebf36cc2374d43a1f",
        step2_parameter_fp="9a053f7a2d3f4ec86b83a2db936f2d4a3153e158c6579a7e00452a1e21fc8020",
        step2_state_tp="d45c74f8b4e4fad041099312103320f34f46199cff9dec8ac48c149ff1586fcf",
    ),
    _WideExpectedDigests(
        variant="hybrid_blockwise_adamw8bit",
        init_parameter_fp="703d4d792e47a29de0c7e67c28476095baaf692ee0bc3ba70152acd82773868a",
        init_state_tp="87d790415e17d75a01c0683c75babb009ef2796f6b68c76762eb093339acd621",
        step1_parameter_fp="2462fb7a69b86ed0378e355d3736f971bacd34edae2ab783f33c7754e7fd8c0a",
        step1_state_tp="69ed26ae094b9c47a1068bc51f868b180134481202a6a9de73bf0d30df940d2f",
        step2_parameter_fp="f36490c4cb4310c5481807de394ddc9d68018a4fedfd88c1b0ef83611a50f57a",
        step2_state_tp="b3be1b52f1df2698a8d56effcc7a8d13821198860b26008378ddca17dd44b67e",
    ),
)


def _wide_optimizer(variant: OptimizerVariant) -> OptimizerConfiguration:
    return OptimizerConfiguration(
        optimizer_variant=variant,
        learning_rate=0.01,
        beta_one=0.9,
        beta_two=0.999,
        optimizer_epsilon=1.0e-8,
        weight_decay=0.1,
        variant_payload=OptimizerVariantPayload(),
    )


def _deterministic_gradients() -> dict[str, FloatTensor]:
    pattern = np.array(
        [0.125 if value == 0.0 else value for value in _FIRST_PATTERN],
        dtype=np.float32,
    )
    gradients: dict[str, FloatTensor] = {}
    for entry_index, spec in enumerate(parameter_specs(_WIDE_MODEL)):
        size = int(np.prod(spec.shape))
        indices = (np.arange(size, dtype=np.int64) + entry_index) % len(_FIRST_PATTERN)
        gradients[spec.name] = pattern[indices].reshape(spec.shape).copy()
    return gradients


def _state_tensorpack_sha256(state: OptimizerState) -> str:
    return hashlib.sha256(encode_tensorpack(optimizer_state_records(_WIDE_PLAN, state))).hexdigest()


def _run_step(
    *,
    optimizer: OptimizerConfiguration,
    parameters: Mapping[str, FloatTensor],
    gradients: Mapping[str, FloatTensor],
    state: OptimizerState,
    freeze_selection: FreezeSelection,
) -> tuple[Mapping[str, FloatTensor], OptimizerState]:
    result = apply_step(
        graph_configuration=_WIDE_MODEL,
        optimizer_configuration=optimizer,
        request=OptimizerStepRequest(
            phase_context=OptimizerOnlyContext(),
            parameter_registry=parameters,
            gradient_registry=GradientRegistry(
                entries=gradients,
                source_parameter_generation_id=state.parameter_generation_id,
            ),
            optimizer_state=state,
            freeze_selection=freeze_selection,
        ),
    )
    return result.parameter_registry, result.optimizer_state


def _reset_block_zero_intermediate(
    state: OptimizerState, intermediate_index: int
) -> OptimizerState:
    assert isinstance(state.payload, AdamW32Payload)
    cohort = (2 * _WIDE_MODEL.model_width) + intermediate_index
    first_products = state.cohort_ages.first_beta_product.copy()
    second_products = state.cohort_ages.second_beta_product.copy()
    first_products[cohort] = np.float32(1.0)
    second_products[cohort] = np.float32(1.0)
    first_moments: dict[str, FloatTensor] = {}
    second_moments: dict[str, FloatTensor] = {}
    for name, first in state.payload.first_moment.items():
        first_copy = first.copy()
        second_copy = state.payload.second_moment[name].copy()
        if name in (
            "blocks.00000000.up_projection.weight",
            "blocks.00000000.gate_projection.weight",
        ):
            first_copy[intermediate_index, :] = np.float32(0.0)
            second_copy[intermediate_index, :] = np.float32(0.0)
        elif name == "blocks.00000000.down_projection.weight":
            first_copy[:, intermediate_index] = np.float32(0.0)
            second_copy[:, intermediate_index] = np.float32(0.0)
        first_moments[name] = first_copy
        second_moments[name] = second_copy
    return OptimizerState(
        optimizer_variant=state.optimizer_variant,
        parameter_generation_id=state.parameter_generation_id,
        cohort_ages=UpdateCohortAgeState(
            first_beta_product=first_products,
            second_beta_product=second_products,
            update_count=state.cohort_ages.update_count,
        ),
        payload=AdamW32Payload(
            first_moment=first_moments,
            second_moment=second_moments,
        ),
    )


class WhenWideOptimizerRoutesUpdate:
    @pytest.mark.parametrize("expected", _WIDE_CASES, ids=("adamw32", "hybrid_blockwise_adamw8bit"))
    def should_match_pinned_digests_when_two_wide_steps_execute(
        self, expected: _WideExpectedDigests
    ) -> None:
        # Given: the 64x64/65x64 two-block wide fixture initialized with seed 23
        optimizer = _wide_optimizer(expected.variant)
        init_parameters = initialize_parameters(
            _WIDE_MODEL, authenticated_initialization_input(_SEED_WIDE_STEPS)
        )
        init_state = create_state(
            graph_configuration=_WIDE_MODEL,
            optimizer_configuration=optimizer,
            parameter_registry=init_parameters,
        )
        gradients = _deterministic_gradients()

        # When: step 1 freezes cohorts {1, 64, 133, 200} and step 2 updates all cohorts
        step1_parameters, step1_state = _run_step(
            optimizer=optimizer,
            parameters=init_parameters,
            gradients=gradients,
            state=init_state,
            freeze_selection=_WIDE_FREEZE,
        )
        step2_parameters, step2_state = _run_step(
            optimizer=optimizer,
            parameters=step1_parameters,
            gradients=gradients,
            state=step1_state,
            freeze_selection=ALL_COHORTS_ACTIVE,
        )

        # Then: initial, step-1, and step-2 parameter fingerprints and state TensorPack
        # SHA-256 digests match the exact hashes pinned by the C++ HIP optimizer tests
        assert parameter_fingerprint(init_parameters) == expected.init_parameter_fp
        assert _state_tensorpack_sha256(init_state) == expected.init_state_tp
        assert parameter_fingerprint(step1_parameters) == expected.step1_parameter_fp
        assert _state_tensorpack_sha256(step1_state) == expected.step1_state_tp
        assert parameter_fingerprint(step2_parameters) == expected.step2_parameter_fp
        assert _state_tensorpack_sha256(step2_state) == expected.step2_state_tp

    def should_match_pinned_digests_when_block_zero_intermediate_cohort_resets(self) -> None:
        # Given: the AdamW32 wide fixture initialized with seed 29 after two updates
        optimizer = _wide_optimizer("adamw32")
        init_parameters = initialize_parameters(
            _WIDE_MODEL, authenticated_initialization_input(_SEED_RESET_COHORT)
        )
        init_state = create_state(
            graph_configuration=_WIDE_MODEL,
            optimizer_configuration=optimizer,
            parameter_registry=init_parameters,
        )
        gradients = _deterministic_gradients()
        once_parameters, once_state = _run_step(
            optimizer=optimizer,
            parameters=init_parameters,
            gradients=gradients,
            state=init_state,
            freeze_selection=ALL_COHORTS_ACTIVE,
        )
        twice_parameters, twice_state = _run_step(
            optimizer=optimizer,
            parameters=once_parameters,
            gradients=gradients,
            state=once_state,
            freeze_selection=ALL_COHORTS_ACTIVE,
        )
        reset_state = _reset_block_zero_intermediate(twice_state, _RESET_INTERMEDIATE_INDEX)

        # When: a third update executes after resetting block 0 intermediate cohort 3
        third_parameters, third_state = _run_step(
            optimizer=optimizer,
            parameters=twice_parameters,
            gradients=gradients,
            state=reset_state,
            freeze_selection=ALL_COHORTS_ACTIVE,
        )

        # Then: every intermediate parameter fingerprint and the post-reset step-3
        # parameter and state TensorPack digests match the C++ HIP test pins exactly
        assert (
            parameter_fingerprint(init_parameters)
            == "51d2707d5e879ef8e978a0f3f445d6221d3b665e6583ce4d8b5e30e8624abfbd"
        )
        assert (
            parameter_fingerprint(once_parameters)
            == "651a6f47e4009ef2f8ff3af08dc5140eb9c406946f638364629870724800163c"
        )
        assert (
            parameter_fingerprint(twice_parameters)
            == "bd15a700de85a9add128f61bf635b6fb049808986d13c6be55c9bfbc139a9be1"
        )
        assert (
            parameter_fingerprint(third_parameters)
            == "860f95a8a17739ac3c47360a23a28bdaecebbc0dd78c1f072ec94392993556d2"
        )
        assert (
            _state_tensorpack_sha256(third_state)
            == "bac9df1252ca575261a4ac742becd4f6801b383aa743b63b8a2b0ecb3cd04ca6"
        )
