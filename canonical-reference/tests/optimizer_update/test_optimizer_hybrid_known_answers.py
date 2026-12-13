"""Independent literal known answers for Hybrid partial blocks and mixed-cohort storage."""

import hashlib
from copy import replace
from math import prod

import numpy as np
from numpy.typing import NDArray

from kamerton_canonical.configuration import (
    ModelConfiguration,
    OptimizerConfiguration,
    OptimizerVariantPayload,
)
from kamerton_canonical.engine import (
    GradientRegistry,
    parameter_fingerprint,
    parameter_specs,
)
from kamerton_canonical.optimizer.cohorts import ALL_COHORTS_ACTIVE, FreezeSelection
from kamerton_canonical.optimizer.state_persistence.codec import (
    BlockwiseMomentEncoding,
    is_q8_eligible,
)
from kamerton_canonical.optimizer.state_persistence.storage import StoredMoment
from kamerton_canonical.optimizer.update.core import (
    HybridBlockwiseAdamW8bitPayload,
    OptimizerState,
    OptimizerStepRequest,
)
from kamerton_canonical.optimizer.update.transaction_generation import OptimizerOnlyContext
from kamerton_canonical.runner.optimizer_composition.optimizer_composition import (
    apply_step,
    create_state,
)
from tests.optimizer_update.test_optimizer_freeze import _q8_graph

type FloatTensor = NDArray[np.float32]
type Registry = dict[str, FloatTensor]

_OUTPUT_WEIGHT = "output_projection.weight"
_MATRIX_COUNT = 5
_ELEMENT_COUNT = 4097
_BLOCK_COUNT = 17
_MIXED_PARAMETER = "blocks.00000000.up_projection.weight"
_FROZEN_COHORT = 129
_TWO_APPLIES = 2
_FIRST_PATTERN = (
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
_SECOND_PATTERN = (
    -0.125,
    0.75,
    -0.5,
    0.25,
    -0.875,
    0.625,
    -0.03125,
    0.015625,
    0.0625,
    -0.0625,
    -0.2,
    0.4,
    -2.0e-4,
    3.0e-4,
    -0.6,
    0.8,
)


def _graph_configuration() -> ModelConfiguration:
    return ModelConfiguration(
        input_width=241,
        model_width=17,
        intermediate_width=241,
        block_count=1,
        output_width=241,
        rms_epsilon=1.0e-6,
        output_bias=True,
    )


def _optimizer_configuration() -> OptimizerConfiguration:
    return OptimizerConfiguration(
        optimizer_variant="hybrid_blockwise_adamw8bit",
        learning_rate=0.01,
        beta_one=0.9,
        beta_two=0.999,
        optimizer_epsilon=1.0e-8,
        weight_decay=0.1,
        variant_payload=OptimizerVariantPayload(),
    )


def _registry(graph: ModelConfiguration, output_weight: float) -> Registry:
    return {
        spec.name: np.full(
            spec.shape, output_weight if spec.name == _OUTPUT_WEIGHT else 0.0, dtype=np.float32
        )
        for spec in parameter_specs(graph)
    }


def _gradient_registry(
    graph: ModelConfiguration, pattern: tuple[float, ...], last: float
) -> Registry:
    gradients = _registry(graph, 0.0)
    repeated = np.tile(np.asarray(pattern, dtype=np.float32), (_ELEMENT_COUNT - 1) // len(pattern))
    gradients[_OUTPUT_WEIGHT] = np.concatenate(
        (repeated, np.asarray([last], dtype=np.float32))
    ).reshape((241, 17))
    return gradients


def _sha256(tensor: NDArray[np.generic]) -> str:
    contiguous = np.ascontiguousarray(tensor)
    if contiguous.dtype == np.dtype(np.float32):
        contiguous = contiguous.astype("<f4", copy=False)
    return hashlib.sha256(contiguous.tobytes(order="C")).hexdigest()


def _payload(state: OptimizerState) -> HybridBlockwiseAdamW8bitPayload:
    assert type(state.payload) is HybridBlockwiseAdamW8bitPayload
    return state.payload


def _encoding(value: StoredMoment) -> BlockwiseMomentEncoding:
    assert type(value) is BlockwiseMomentEncoding
    return value


class WhenThe4097ElementHybridStateIsFresh:
    def should_match_literal_partial_block_and_age_payload_digests(self) -> None:
        # Given: all five matrix roles contain 4097 elements while controls remain one-dimensional
        graph = _graph_configuration()
        assert all(
            prod(spec.shape) == _ELEMENT_COUNT
            for spec in parameter_specs(graph)
            if spec.kind == "matrix_weight"
        )

        # When: fresh Hybrid state is materialized
        state = create_state(
            graph_configuration=graph,
            optimizer_configuration=_optimizer_configuration(),
            parameter_registry=_registry(graph, 1.0),
        )

        # Then: exact code, partial-scale, and age bytes match the independent known answers
        payload = _payload(state)
        eligible = tuple(spec for spec in parameter_specs(graph) if is_q8_eligible(spec))
        assert len(eligible) == _MATRIX_COUNT
        for spec in eligible:
            first = _encoding(payload.first_moment[spec.name])
            second = _encoding(payload.second_moment[spec.name])
            assert first.moment_scale.shape == (_BLOCK_COUNT,)
            assert second.moment_scale.shape == (_BLOCK_COUNT,)
            assert _sha256(first.moment_code) == (
                "43895bf0b037244730b845c1f030e974fb957e3a58ae5c5efb9a9b50d167dc11"
            )
            assert _sha256(second.moment_code) == (
                "b587fa297299ce9c602e58292b51379402bf7b1074f6b18679c2fb871c917ca8"
            )
            assert _sha256(first.moment_scale) == (
                "1751ac12e70e15b4f76c16775cd329ae55973b612521dab2de828a5cdb6c8ab3"
            )
        assert _sha256(state.cohort_ages.first_beta_product) == (
            "3ae677fafdcd1ab2e170f7e30706d8d8ddf56404a363484958557ce31caadfc4"
        )


class WhenThe4097ElementHybridTrajectoryTakesTwoSteps:
    def should_match_the_independent_decode_update_encode_known_answers(self) -> None:
        # Given: two nonuniform gradient patterns that expose both storage-loss feedback errors
        graph = _graph_configuration()
        parameters = _registry(graph, 1.0)
        first_gradients = _gradient_registry(graph, _FIRST_PATTERN, -0.333)
        second_gradients = _gradient_registry(graph, _SECOND_PATTERN, 0.222)
        optimizer = _optimizer_configuration()

        # When: stored q8 from step one feeds step two before only the next state is encoded
        first = apply_step(
            graph_configuration=graph,
            optimizer_configuration=optimizer,
            request=OptimizerStepRequest(
                phase_context=OptimizerOnlyContext(),
                parameter_registry=parameters,
                gradient_registry=GradientRegistry(
                    entries=first_gradients,
                    source_parameter_generation_id=parameter_fingerprint(parameters),
                ),
                optimizer_state=create_state(
                    graph_configuration=graph,
                    optimizer_configuration=optimizer,
                    parameter_registry=parameters,
                ),
                freeze_selection=ALL_COHORTS_ACTIVE,
            ),
        )
        second = apply_step(
            graph_configuration=graph,
            optimizer_configuration=optimizer,
            request=OptimizerStepRequest(
                phase_context=OptimizerOnlyContext(),
                parameter_registry=first.parameter_registry,
                gradient_registry=GradientRegistry(
                    entries=second_gradients,
                    source_parameter_generation_id=(first.optimizer_state.parameter_generation_id),
                ),
                optimizer_state=first.optimizer_state,
                freeze_selection=ALL_COHORTS_ACTIVE,
            ),
        )

        # Then: parameter and stored-state payloads equal the independently derived literals
        assert _sha256(first.parameter_registry[_OUTPUT_WEIGHT]) == (
            "6248ba233de3c13bf02e5e17a5f6d0591dadc0f23eee4f7e2a7c02b900dd2b55"
        )
        assert _sha256(second.parameter_registry[_OUTPUT_WEIGHT]) == (
            "fbc233a6183e2d8efb4ea172232b473e90d32aadc7ca2d1dc4d072e97f5fbfa3"
        )
        second_payload = _payload(second.optimizer_state)
        second_first = _encoding(second_payload.first_moment[_OUTPUT_WEIGHT])
        second_second = _encoding(second_payload.second_moment[_OUTPUT_WEIGHT])
        assert _sha256(second_first.moment_code) == (
            "766c0f1efca31e59a9e45dc6f082ae51c807aacaae39c7d5d46292e4f1f7c428"
        )
        assert _sha256(second_first.moment_scale) == (
            "689b6d97289c973d1da4c57752748b216d108442d065fcae6a90ac70253df442"
        )
        assert _sha256(second_second.moment_code) == (
            "acabae5358b99e03ede913fa7967d32313ad53403f448e2c4f58f64ffaa98202"
        )
        assert _sha256(second_second.moment_scale) == (
            "f809feb34de6f9da1d1f52d9fe1ffb7032290a9d2677420e8763905ccfe948c4"
        )


def _with_warm_mixed_block(state: OptimizerState) -> OptimizerState:
    payload = _payload(state)
    first, second = dict(payload.first_moment), dict(payload.second_moment)
    for entries, scale in ((first, 1.0), (second, 3.0)):
        prior = _encoding(entries[_MIXED_PARAMETER])
        codes, scales = prior.moment_code.copy(), prior.moment_scale.copy()
        codes.reshape(-1)[:256] = np.uint8(255)
        scales[0] = np.float32(scale)
        entries[_MIXED_PARAMETER] = replace(prior, moment_code=codes, moment_scale=scales)
    return replace(
        state,
        payload=replace(payload, first_moment=first, second_moment=second),
        cohort_ages=replace(
            state.cohort_ages,
            first_beta_product=np.full_like(state.cohort_ages.first_beta_product, 0.5),
            second_beta_product=np.full_like(state.cohort_ages.second_beta_product, 0.5),
            update_count=1,
        ),
    )


class WhenAWarmHybridBlockContainsFrozenAndActiveCohorts:
    def should_match_independent_complete_block_codes_and_scales(self) -> None:
        # Given: four rows share a block; row one owns cohort 129 and starts with m=1, v=3.
        graph = _q8_graph()
        optimizer = replace(_optimizer_configuration(), beta_one=0.5, beta_two=0.5)
        parameters, gradients = _registry(graph, 0.0), _registry(graph, 0.0)
        parameters[_MIXED_PARAMETER].fill(np.float32(0.25))
        gradients[_MIXED_PARAMETER].reshape(-1)[:256] = np.float32(3.0)
        state = _with_warm_mixed_block(
            create_state(
                graph_configuration=graph,
                optimizer_configuration=optimizer,
                parameter_registry=parameters,
            )
        )
        frozen_parameter_bytes = parameters[_MIXED_PARAMETER][1].tobytes()

        # When: row one freezes while the other three rows receive gradient three.
        result = apply_step(
            graph_configuration=graph,
            optimizer_configuration=optimizer,
            request=OptimizerStepRequest(
                phase_context=OptimizerOnlyContext(),
                parameter_registry=parameters,
                gradient_registry=GradientRegistry(
                    entries=gradients,
                    source_parameter_generation_id=state.parameter_generation_id,
                ),
                optimizer_state=state,
                freeze_selection=FreezeSelection(update_cohort_ordinals=(str(_FROZEN_COHORT),)),
            ),
        )

        # Then: exact dyadic arithmetic gives active m=(1+3)/2=2 and v=(3+9)/2=6.
        # Frozen m=1,v=3 normalize to 1/2: protected scale-one KAT codes are 219 and 183.
        payload = _payload(result.optimizer_state)
        for entries, zero_code, frozen_code, scale in (
            (payload.first_moment, 127, 219, 2.0),
            (payload.second_moment, 0, 183, 6.0),
        ):
            actual = _encoding(entries[_MIXED_PARAMETER])
            expected_codes = np.full((64, 64), zero_code, dtype=np.uint8)
            expected_codes[:4] = np.uint8(255)
            expected_codes[1] = np.uint8(frozen_code)
            expected_scales = np.zeros(16, dtype=np.float32)
            expected_scales[0] = np.float32(scale)
            assert actual.moment_code.tobytes() == expected_codes.tobytes()
            assert actual.moment_scale.tobytes() == expected_scales.tobytes()
        assert result.parameter_registry[_MIXED_PARAMETER][1].tobytes() == frozen_parameter_bytes
        ages = result.optimizer_state.cohort_ages
        expected_products = np.full(258, 0.25, dtype=np.float32)
        expected_products[_FROZEN_COHORT] = np.float32(0.5)
        assert ages.first_beta_product.tobytes() == expected_products.tobytes()
        assert ages.second_beta_product.tobytes() == expected_products.tobytes()
        assert ages.update_count == _TWO_APPLIES
