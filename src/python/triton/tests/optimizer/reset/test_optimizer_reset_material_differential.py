"""Given/When/Then differential proof that Triton's reset-material provider matches the oracle.

Under Route 2 Triton owns reset material. The canonical provider is imported only here, as a test
oracle; Triton product code never imports it (test_canonical_contract_closure pins that). Every
accepted row compares all three slices of every selection bit for bit, their metadata and
digests, and the result identities, then passes Triton's result through the seam's own decoder.
The row matrix covers single and multi-block models, first/middle/last neurons and blocks,
small, q8-threshold and block256-crossing widths, several seeds and generations 1..30023997.
Shared Python/reference producing primitives count once: matching reset
values is not independent RNG/reset-value evidence. Optimizer/reset-state behavior remains
independent where applicable, outside this value-agreement claim.
"""

import hashlib

import pytest
from kamerton_canonical import random_number_generation as shared_random
from kamerton_canonical.optimizer.neuron_reset.neuron_reset_material import (
    authenticate_and_decode_reset_material,
)
from kamerton_canonical.optimizer.ports import (
    OptimizerResetMaterialProviderPort,
    OptimizerResetMaterialRequest,
    OptimizerResetMaterialResult,
    OptimizerResetSliceMaterial,
    OptimizerResetTensorMaterial,
    optimizer_parameter_specifications,
)
from kamerton_canonical.runner.optimizer_composition.optimizer_reset_material import (
    canonical_optimizer_reset_material_provider,
)
from kamerton_python_shared.random_number_generation import (
    explicit_neuron_reset_address as neuron_reset_address,
)

from kamerton_triton.configuration import AdmittedConfiguration, OptimizerVariant
from kamerton_triton.optimizer.reset import OptimizerResetPorts, reset_state
from kamerton_triton.runner.reset.optimizer_reset_material import (
    OptimizerResetAuthority,
    ResetMaterialError,
    ResetMaterialErrorCode,
    optimizer_reset_material_provider,
)
from tests.optimizer.reset.optimizer_reset_material_test_support import (
    Coordinate,
    authority,
    canonical_plan,
    lineage_record,
    material_request,
    payload,
    selections,
)
from tests.optimizer.reset.optimizer_reset_test_support import (
    FixedResetOperations,
    current_state_and_ledger,
    reset_request,
)
from tests.optimizer.state.optimizer_state_test_support import (
    FixedParameterSource,
    OptimizerFixtureSettings,
    optimizer_configuration,
)
from tests.random_number_generation.initialization_authority_test_support import (
    initialization_record_for,
    reset_authority,
)

_ADAMW32 = OptimizerVariant.ADAMW32
_Q8 = OptimizerVariant.HYBRID_BLOCKWISE_ADAMW8BIT
_ROLES = ("up_projection_row", "gate_projection_row", "down_projection_column")
_THREE_BLOCKS = OptimizerFixtureSettings(
    model_width=5, intermediate_width=7, block_count=3, output_bias=False
)
# OPT-STATE-001 threshold4096: 64*64 block matrices are exactly the smallest q8-eligible tensors.
_Q8_THRESHOLD = OptimizerFixtureSettings(
    input_width=3, model_width=64, intermediate_width=64, block_count=2, output_width=2
)
# 257-wide rows straddle one 256-element q8 block boundary inside every reset slice.
_BLOCK256_CROSSING = OptimizerFixtureSettings(
    input_width=3, model_width=257, intermediate_width=16, output_width=2
)


def _requested(
    variant: OptimizerVariant,
    settings: OptimizerFixtureSettings,
    parameter_seed: int,
    coordinates: tuple[Coordinate, ...],
) -> tuple[AdmittedConfiguration, OptimizerResetAuthority, OptimizerResetMaterialRequest]:
    configuration = optimizer_configuration(variant, settings)
    record = lineage_record(configuration, parameter_seed)
    oracle_authority = authority(configuration, record)
    request = material_request(
        configuration, oracle_authority, record, selections(configuration, coordinates)
    )
    own_authority = OptimizerResetAuthority(
        configuration_payload=oracle_authority.configuration_payload,
        configuration_byte_count=oracle_authority.configuration_byte_count,
        configuration_digest=oracle_authority.configuration_digest,
        initialization_record_payload=oracle_authority.initialization_record_payload,
        initialization_record_byte_count=oracle_authority.initialization_record_byte_count,
        initialization_record_digest=oracle_authority.initialization_record_digest,
    )
    return configuration, own_authority, request


def _tensor_facts(material: OptimizerResetTensorMaterial) -> tuple[object, ...]:
    return (
        material.parameter_name,
        material.axis,
        material.fixed_index,
        material.extent,
        material.element_count,
        material.payload_sha256,
        payload(material),
    )


def _slice_facts(material: OptimizerResetSliceMaterial) -> tuple[object, ...]:
    return (
        material.selection,
        *(_tensor_facts(getattr(material, role)) for role in _ROLES),
    )


def _result_facts(result: OptimizerResetMaterialResult) -> tuple[object, ...]:
    return (
        result.request,
        result.provider_identity,
        result.seed_identity,
        result.route_identity,
        result.initialization_lineage_identity_sha256,
        tuple(_slice_facts(material) for material in result.slices),
    )


class WhenPythonTritonAndTheOracleMaterializeTheSameRequest:
    @pytest.mark.parametrize(
        ("variant", "settings", "parameter_seed", "coordinates"),
        [
            pytest.param(
                _ADAMW32, OptimizerFixtureSettings(), 0, ((0, 1, 1),), id="adamw32_prng001_slice"
            ),
            pytest.param(_Q8, OptimizerFixtureSettings(), 0, ((0, 1, 1),), id="q8_prng001_slice"),
            pytest.param(
                _ADAMW32,
                OptimizerFixtureSettings(),
                1,
                ((0, 0, 1), (0, 2, 2)),
                id="adamw32_single_block_first_and_last_neuron_seed_one",
            ),
            pytest.param(
                _ADAMW32,
                _THREE_BLOCKS,
                0x0123_4567_89AB_CDEF,
                ((0, 0, 1), (1, 3, 2), (2, 6, 30_023_997)),
                id="adamw32_three_blocks_first_middle_last",
            ),
            pytest.param(
                _Q8,
                _THREE_BLOCKS,
                0xDEAD_BEEF_0000_0001,
                ((1, 0, 5), (1, 6, 9)),
                id="q8_three_blocks_middle_block_edges",
            ),
            pytest.param(
                _Q8,
                _Q8_THRESHOLD,
                0xFFFF_FFFF_FFFF_FFFF,
                ((0, 0, 1), (1, 63, 7)),
                id="q8_threshold_width_maximum_seed",
            ),
            pytest.param(
                _Q8,
                _BLOCK256_CROSSING,
                2,
                ((0, 15, 1),),
                id="q8_block256_crossing_rows_last_neuron",
            ),
        ],
    )
    def should_return_bit_identical_material_when_request_is_authenticated(
        self,
        variant: OptimizerVariant,
        settings: OptimizerFixtureSettings,
        parameter_seed: int,
        coordinates: tuple[Coordinate, ...],
    ) -> None:
        # Given: one exact authority and request, presented to python_triton and to the test oracle
        configuration, own_authority, request = _requested(
            variant, settings, parameter_seed, coordinates
        )
        provider = optimizer_reset_material_provider(authority=own_authority)
        oracle = canonical_optimizer_reset_material_provider(
            authority=authority(configuration, lineage_record(configuration, parameter_seed))
        )

        # When: both materialize every selected slice
        own = provider.materialize_reset_material(request)
        expected = oracle.materialize_reset_material(request)

        # Then: request echo, identities, slice metadata, digests and every byte are equal
        assert isinstance(provider, OptimizerResetMaterialProviderPort)
        assert _result_facts(own) == _result_facts(expected)
        assert own.request == request
        assert all(
            getattr(material, role).payload_sha256
            == hashlib.sha256(payload(getattr(material, role))).hexdigest()
            for material in own.slices
            for role in _ROLES
        )

    @pytest.mark.parametrize(
        ("variant", "settings", "parameter_seed", "coordinates"),
        [
            pytest.param(
                _ADAMW32, OptimizerFixtureSettings(), 0, ((0, 1, 1),), id="adamw32_prng001_slice"
            ),
            pytest.param(_Q8, OptimizerFixtureSettings(), 0, ((0, 1, 1),), id="q8_prng001_slice"),
            pytest.param(
                _ADAMW32,
                OptimizerFixtureSettings(),
                1,
                ((0, 0, 1), (0, 2, 2)),
                id="adamw32_single_block_first_and_last_neuron_seed_one",
            ),
            pytest.param(
                _ADAMW32,
                _THREE_BLOCKS,
                0x0123_4567_89AB_CDEF,
                ((0, 0, 1), (1, 3, 2), (2, 6, 30_023_997)),
                id="adamw32_three_blocks_first_middle_last",
            ),
            pytest.param(
                _Q8,
                _THREE_BLOCKS,
                0xDEAD_BEEF_0000_0001,
                ((1, 0, 5), (1, 6, 9)),
                id="q8_three_blocks_middle_block_edges",
            ),
            pytest.param(
                _Q8,
                _Q8_THRESHOLD,
                0xFFFF_FFFF_FFFF_FFFF,
                ((0, 0, 1), (1, 63, 7)),
                id="q8_threshold_width_maximum_seed",
            ),
            pytest.param(
                _Q8,
                _BLOCK256_CROSSING,
                2,
                ((0, 15, 1),),
                id="q8_block256_crossing_rows_last_neuron",
            ),
        ],
    )
    def should_pass_the_seam_decoder_and_close_every_source_when_consumed(
        self,
        variant: OptimizerVariant,
        settings: OptimizerFixtureSettings,
        parameter_seed: int,
        coordinates: tuple[Coordinate, ...],
    ) -> None:
        # Given: python_triton's result for one authenticated request
        configuration, own_authority, request = _requested(
            variant, settings, parameter_seed, coordinates
        )
        own = optimizer_reset_material_provider(authority=own_authority).materialize_reset_material(
            request
        )
        provided = tuple(
            tuple(payload(getattr(material, role)) for role in _ROLES) for material in own.slices
        )
        plan = canonical_plan(configuration)

        # When: the reset seam's own two-pass decoder authenticates and consumes it
        decoded = authenticate_and_decode_reset_material(
            parameter_plan=plan,
            current_parameter_generation_id=request.current_parameter_generation_id,
            specifications=optimizer_parameter_specifications(plan),
            request=request,
            result=own,
        )

        # Then: every slice decodes to its exact provided bytes and every source is then closed
        assert len(decoded) == len(request.selections) == len(provided)
        for materialized, original, payloads in zip(decoded, own.slices, provided, strict=True):
            assert materialized.selection == original.selection
            for role, provided_payload in zip(_ROLES, payloads, strict=True):
                tensor = getattr(materialized, role)
                assert tensor.size == settings.model_width
                assert tensor.astype("<f4").tobytes() == provided_payload
                with pytest.raises(ResetMaterialError) as captured:
                    getattr(original, role).little_endian_fp32_source.open_source()
                assert captured.value.code is ResetMaterialErrorCode.SOURCE_CLOSED

    def should_return_identical_material_when_only_the_optimizer_variant_differs(self) -> None:
        # Given: one q8-threshold model, seed and coordinate under AdamW32 and blockwise q8
        results = []
        for variant in (_ADAMW32, _Q8):
            _configuration, own_authority, request = _requested(
                variant, _Q8_THRESHOLD, 3, ((1, 17, 4),)
            )

            # When: python_triton materializes the reset for each optimizer-state configuration
            results.append(
                optimizer_reset_material_provider(
                    authority=own_authority
                ).materialize_reset_material(request)
            )

        # Then: material carries no optimizer state, so its slices are equal across variants
        adamw32, q8 = results
        assert adamw32.request.configuration_digest != q8.request.configuration_digest
        assert tuple(_slice_facts(material) for material in adamw32.slices) == tuple(
            _slice_facts(material) for material in q8.slices
        )


class WhenTheProviderFeedsTheExistingResetSeam:
    @pytest.mark.parametrize(
        "variant",
        [pytest.param(_ADAMW32, id="adamw32"), pytest.param(_Q8, id="hybrid_blockwise_adamw8bit")],
    )
    def should_publish_the_oracle_event_generation_ledger_and_uploads_when_wired(
        self, variant: OptimizerVariant
    ) -> None:
        # Given: Triton's unchanged reset transaction with each provider in the same port bundle
        configuration = optimizer_configuration(variant)
        source = FixedParameterSource()
        current = current_state_and_ledger(configuration, source)
        request = reset_request(
            configuration,
            source.generation_id,
            current.neuron_reset_generation_ledger,
            ((0, 0), (0, 2)),
        )
        providers = (
            optimizer_reset_material_provider(authority=reset_authority(configuration)),
            canonical_optimizer_reset_material_provider(authority=reset_authority(configuration)),
        )

        # When: optim.reset_state consumes each provider through OptimizerResetPorts
        published = []
        for provider in providers:
            device = FixedResetOperations()
            result = reset_state(
                configuration,
                source,
                current,
                request,
                OptimizerResetPorts(
                    initialization_record=initialization_record_for(configuration),
                    reset_material_provider=provider,
                    device_operations=device,
                ),
            )
            published.append(
                (
                    result.event_payload,
                    result.event_sha256,
                    result.parameters.parameter_generation_id,
                    result.neuron_reset_generation_ledger_payload,
                    tuple(
                        (upload.purpose, upload.shape, upload.payload)
                        for upload in device.upload_requests
                    ),
                )
            )

        # Then: event, generation, ledger and every placed upload are byte-identical
        own, expected = published
        assert own == expected
        assert own[4]


class WhenTheFamilyAddressIsComparedWithTheReferenceLeaf:
    @pytest.mark.parametrize(
        ("ordinal", "generation", "block_counter"),
        [
            pytest.param(1, 1, 0, id="first_matrix_first_generation"),
            pytest.param(9, 3, 31, id="three_blocks_last_down_middle_neuron"),
            pytest.param(6, 30_023_997, 4095, id="wide_down_maximum_generation"),
            pytest.param(
                300_000_000, 30_023_997, 4_611_686_014_132_420_608, id="complete_domain_maximum"
            ),
        ],
    )
    def should_equal_the_leaf_address_for_every_attempt_when_coordinates_sweep_the_domain(
        self, ordinal: int, generation: int, block_counter: int
    ) -> None:
        # Given: one reset draw coordinate and all 256 sampler attempts
        attempts = range(256)

        # When: the family doorway and reference consumed address map are both evaluated
        own = tuple(
            neuron_reset_address(
                random_matrix_ordinal=ordinal,
                neuron_reset_generation=generation,
                element_index=block_counter,
                sampler_attempt=attempt,
            )
            for attempt in attempts
        )
        consumed = tuple(
            shared_random.explicit_neuron_reset_address(
                neuron_reset_generation=generation,
                random_matrix_ordinal=ordinal,
                element_index=block_counter,
                sampler_attempt=attempt,
            )
            for attempt in attempts
        )

        # Then: the stream, counter and lane pair python_triton admits are the ones the leaf samples
        assert own == consumed
