"""Given/When/Then parity of python_triton's own reset-material decoding with the canonical oracle.

python_triton now owns the reset seam's request authentication, result decoding, block weight names,
update-cohort ordinals and reset-slice digests (optimizer.reset_material). Canonical
neuron_reset_material is imported only through the test support, as an oracle: every valid row must
decode to the oracle's exact bytes and every forged row must be refused by both.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pytest
from kamerton_canonical.configuration import ConfigurationError
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.optimizer.cohorts import (
    intermediate_update_cohort_ordinal as oracle_cohort_ordinal,
)
from kamerton_canonical.optimizer.neuron_reset.neuron_reset_material import (
    block_weight_names as oracle_block_weight_names,
)
from kamerton_canonical.optimizer.neuron_reset.neuron_reset_material import (
    reset_slice_sha256 as oracle_reset_slice_sha256,
)
from kamerton_canonical.optimizer.ports import optimizer_parameter_specifications
from kamerton_canonical.runner.optimizer_composition.optimizer_reset_records import (
    reset_slice_sha256,
)

from kamerton_triton.configuration import OptimizerVariant, plan_parameter_shapes
from kamerton_triton.optimizer import OptimizerStateError, OptimizerStateErrorCode
from kamerton_triton.optimizer.reset_material import material_reader
from kamerton_triton.runner.reset.optimizer_reset_material import (
    ResetMaterialError,
    ResetMaterialErrorCode,
)
from tests.optimizer.reset.optimizer_reset_material_test_support import (
    canonical_plan,
    forged_selection,
    provider_fixture,
    tampered_request,
)
from tests.optimizer.state.optimizer_state_test_support import (
    OptimizerFixtureSettings,
    optimizer_configuration,
)
from tests.runner.reset.reset_material_parity_test_support import (
    NONFINITE_BINARY32,
    ROLES,
    ForgedSource,
    ResultForgery,
    first_row_bytes,
    forged_selection_request,
    fresh_result,
    oracle_decode,
    oracle_request_check,
    own_decode,
    own_request_check,
    slice_with_selection,
    with_served_bytes,
    with_tensor,
)

_THREE_BLOCKS = OptimizerFixtureSettings(
    model_width=5, intermediate_width=7, block_count=3, output_bias=False
)


def _refused_by_own(action: Callable[[], object]) -> bool:
    try:
        action()
    except OptimizerStateError as error:
        return error.code is OptimizerStateErrorCode.INVALID_ARTIFACT
    return False


def _refused_by_oracle(action: Callable[[], object]) -> bool:
    try:
        action()
    except (CanonicalReferenceError, ConfigurationError):
        return True
    return False


class WhenAValidProviderResultIsDecoded:
    def should_return_the_oracle_bytes_and_close_every_source_when_consumed(self) -> None:
        # Given: one valid request and two fresh python_triton provider results for the same request
        fixture = provider_fixture()
        own_result, oracle_result = fresh_result(fixture), fresh_result(fixture)

        # When: python_triton's decoder and the canonical oracle decoder consume one result each
        own = own_decode(fixture, own_result)
        expected = oracle_decode(fixture, oracle_result)

        # Then: every slice decodes to identical bytes and python_triton closed all of its sources
        assert own == expected and len(own) == 1 and all(len(value) == 3 for value in own)
        for role in ROLES:
            with pytest.raises(ResetMaterialError) as captured:
                getattr(own_result.slices[0], role).little_endian_fp32_source.open_source()
            assert captured.value.code is ResetMaterialErrorCode.SOURCE_CLOSED


class WhenAForgedProviderResultIsDecoded:
    @pytest.mark.parametrize(
        "forge",
        [
            pytest.param(
                lambda result: replace(result, provider_identity="other"), id="provider_identity"
            ),
            pytest.param(
                lambda result: replace(result, route_identity="other"), id="route_identity"
            ),
            pytest.param(lambda result: replace(result, seed_identity="0x" + "0" * 16), id="seed"),
            pytest.param(
                lambda result: replace(result, initialization_lineage_identity_sha256="2" * 64),
                id="lineage",
            ),
            pytest.param(
                lambda result: replace(
                    result, request=tampered_request(result.request, configuration_digest="3" * 64)
                ),
                id="request_echo",
            ),
            pytest.param(lambda result: replace(result, slices=()), id="slice_count"),
            pytest.param(
                lambda result: slice_with_selection(result, neuron_reset_generation=2),
                id="selection_echo",
            ),
            pytest.param(
                lambda result: with_tensor(result, "up_projection_row", parameter_name="other"),
                id="parameter_name",
            ),
            pytest.param(
                lambda result: with_tensor(result, "gate_projection_row", axis=1), id="axis"
            ),
            pytest.param(
                lambda result: with_tensor(result, "down_projection_column", fixed_index=0),
                id="fixed_index",
            ),
            pytest.param(
                lambda result: with_tensor(result, "up_projection_row", extent=3), id="extent"
            ),
            pytest.param(
                lambda result: with_tensor(result, "up_projection_row", element_count=3),
                id="element_count",
            ),
            pytest.param(
                lambda result: with_tensor(result, "up_projection_row", payload_sha256="4" * 64),
                id="payload_digest",
            ),
            pytest.param(
                lambda result: with_served_bytes(result, first_row_bytes(result)[:-4]),
                id="short_source",
            ),
            pytest.param(
                lambda result: with_served_bytes(result, first_row_bytes(result) + b"\0\0\0\0"),
                id="trailing_source_bytes",
            ),
            pytest.param(
                lambda result: with_served_bytes(result, first_row_bytes(result), declared=4),
                id="declared_byte_count",
            ),
        ],
    )
    def should_be_refused_by_python_triton_and_by_the_oracle(self, forge: ResultForgery) -> None:
        # Given: one valid request and one forged field in each of two fresh results
        fixture = provider_fixture()
        own_result, oracle_result = forge(fresh_result(fixture)), forge(fresh_result(fixture))

        # When: python_triton's decoder and the canonical oracle decoder consume their forged result
        own_refused = _refused_by_own(lambda: own_decode(fixture, own_result))
        oracle_refused = _refused_by_oracle(lambda: oracle_decode(fixture, oracle_result))

        # Then: both refuse the same forgery; neither decodes it
        assert (own_refused, oracle_refused) == (True, True)

    def should_refuse_nonfinite_material_and_close_its_forged_source_when_digests_match(
        self,
    ) -> None:
        # Given: a first up-projection row whose last element is +infinity with a matching digest
        fixture = provider_fixture()
        result = fresh_result(fixture)
        served = first_row_bytes(result)[:-4] + NONFINITE_BINARY32
        forged = with_served_bytes(result, served)
        forged = with_tensor(
            forged,
            "up_projection_row",
            payload_sha256=hashlib.sha256(served).hexdigest(),
        )
        source = forged.slices[0].up_projection_row.little_endian_fp32_source
        assert isinstance(source, ForgedSource)

        # When: python_triton's decoder consumes it
        with pytest.raises(OptimizerStateError) as refused:
            own_decode(fixture, forged)

        # Then: the strict binary32 rule refuses it as non-finite and the source was still closed
        assert refused.value.code is OptimizerStateErrorCode.NONFINITE_VALUE
        assert source.closed


# Default fixture: D=2, F=3, one block, so (0, i) has update-cohort ordinal D + D + i = 4 + i.


class WhenAForgedMaterialRequestIsAuthenticated:
    @pytest.mark.parametrize(
        "changes",
        [
            pytest.param({"configuration_identity": "other"}, id="configuration_identity"),
            pytest.param({"configuration_digest": "A" * 64}, id="uppercase_digest"),
            pytest.param({"current_parameter_generation_id": "5" * 64}, id="generation"),
            pytest.param({"parameter_seed_identity": ""}, id="empty_seed"),
            pytest.param({"initialization_lineage_identity_sha256": "x"}, id="lineage_form"),
            pytest.param({"prng_semantics_id": "unknown_prng_law_a"}, id="prng_law"),
            pytest.param({"prng_semantics_id": True}, id="prng_law_boolean"),
            pytest.param({"prng_semantics_id": "6" * 64}, id="prng_digest_is_not_a_law"),
        ],
    )
    def should_be_refused_by_python_triton_and_by_the_oracle(
        self, changes: dict[str, object]
    ) -> None:
        # Given: the valid seam request with exactly one forged authority field
        fixture = provider_fixture()
        request = tampered_request(fixture.request, **changes)

        # When: python_triton and the oracle authenticate it
        refused = (
            _refused_by_own(lambda: own_request_check(fixture, request)),
            _refused_by_oracle(lambda: oracle_request_check(fixture, request)),
        )

        # Then: both refuse; the valid request itself is accepted by both
        assert refused == (True, True)
        own_request_check(fixture, fixture.request)
        oracle_request_check(fixture, fixture.request)

    @pytest.mark.parametrize(
        "chosen",
        [
            pytest.param((), id="empty"),
            pytest.param(
                (forged_selection(0, 1, 5, 1), forged_selection(0, 1, 5, 1)), id="duplicate"
            ),
            pytest.param(
                (forged_selection(0, 2, 6, 1), forged_selection(0, 1, 5, 1)), id="unsorted"
            ),
            pytest.param((forged_selection(0, 1, 4, 1),), id="cohort_ordinal"),
            pytest.param((forged_selection(0, 3, 7, 1),), id="intermediate_range"),
            pytest.param((forged_selection(1, 0, 9, 1),), id="block_range"),
            pytest.param((forged_selection(0, 1, 5, 0),), id="generation_zero"),
            pytest.param((forged_selection(0, 1, 5, 30_023_998),), id="generation_above_domain"),
            pytest.param(((0, 1, 5, 1),), id="not_a_seam_selection"),
        ],
    )
    def should_refuse_forged_selections_with_the_oracle(self, chosen: tuple[object, ...]) -> None:
        # Given: the valid seam request with a forged selection tuple
        fixture = provider_fixture()
        request = forged_selection_request(fixture.request, chosen)

        # When: python_triton and the oracle authenticate it
        refused = (
            _refused_by_own(lambda: own_request_check(fixture, request)),
            _refused_by_oracle(lambda: oracle_request_check(fixture, request)),
        )

        # Then: both refuse the forged selection
        assert refused == (True, True)


class WhenPlanDerivedResetIdentitiesAreComputed:
    @pytest.mark.parametrize(
        "variant",
        [
            pytest.param(OptimizerVariant.ADAMW32, id="adamw32"),
            pytest.param(
                OptimizerVariant.HYBRID_BLOCKWISE_ADAMW8BIT, id="hybrid_blockwise_adamw8bit"
            ),
        ],
    )
    def should_equal_the_oracle_names_and_ordinals_for_every_coordinate(
        self, variant: OptimizerVariant
    ) -> None:
        # Given: a three-block model and both plans (python_triton's own and the oracle's)
        configuration = optimizer_configuration(variant, _THREE_BLOCKS)
        model = configuration.model_configuration
        plan, oracle_plan = plan_parameter_shapes(model), canonical_plan(configuration)
        specifications = optimizer_parameter_specifications(oracle_plan)

        # When: every block triple and every block-intermediate ordinal is derived by both
        names = [
            material_reader.block_weight_names(plan, block) for block in range(model.block_count)
        ]
        ordinals = [
            material_reader.intermediate_update_cohort_ordinal(model, block, index)
            for block in range(model.block_count)
            for index in range(model.intermediate_width)
        ]

        # Then: python_triton's own derivation equals the oracle's everywhere
        assert names == [
            oracle_block_weight_names(specifications, block) for block in range(model.block_count)
        ]
        assert ordinals == [
            oracle_cohort_ordinal(oracle_plan, block, index)
            for block in range(model.block_count)
            for index in range(model.intermediate_width)
        ]

    @pytest.mark.parametrize(
        ("name", "values"),
        [
            pytest.param("blocks.00000000.up_projection.weight", (0.25, -1.5), id="two"),
            pytest.param("blocks.00000002.down_projection.weight", (1.0,), id="one"),
            pytest.param("blocks.00000001.gate_projection.weight", tuple(range(-4, 5)), id="nine"),
        ],
    )
    def should_equal_the_oracle_reset_slice_digest(
        self, name: str, values: tuple[float, ...]
    ) -> None:
        # Given: one exact binary32 slice as little-endian bytes and as the oracle's array
        tensor = np.asarray(values, dtype="<f4")
        payload = tensor.tobytes()

        # When: both bind the slice to its name, dtype, shape and bytes
        own = reset_slice_sha256(name, payload)

        # Then: the domain-bound digests are identical
        assert own == oracle_reset_slice_sha256(name, tensor)
