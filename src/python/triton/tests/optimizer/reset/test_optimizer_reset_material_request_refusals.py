"""Given/When/Then refusals of forged reset-material requests, checked against the oracle.

Every row forges exactly one request or selection value, names the exact python_triton
ResetMaterialErrorCode that must fire, and requires the canonical test oracle to refuse the same
request as well; a refused selection must also leave the sampler untouched, and the reset seam
must surface a provider refusal atomically. The oracle is imported only by tests.
"""

from collections.abc import Callable

import pytest
from kamerton_canonical.optimizer.ports import OptimizerResetMaterialRequest
from kamerton_canonical.runner.optimizer_composition.optimizer_reset_material import (
    canonical_optimizer_reset_material_provider,
)

from kamerton_triton.configuration import OptimizerVariant
from kamerton_triton.optimizer import OptimizerStateError, OptimizerStateErrorCode
from kamerton_triton.optimizer.reset import OptimizerResetPorts, reset_state
from kamerton_triton.random_number_generation.neuron_reset_sampler import (
    NeuronResetNormalSampler,
)
from kamerton_triton.runner.reset.optimizer_reset_material import (
    ResetMaterialError,
    ResetMaterialErrorCode,
    optimizer_reset_material_provider,
)
from tests.optimizer.reset.optimizer_reset_material_test_support import (
    FIXTURE_SEED,
    ORACLE_REFUSALS,
    authority,
    forged_selection,
    lineage_record,
    provider_fixture,
    tampered_request,
)
from tests.optimizer.reset.optimizer_reset_test_support import (
    FixedResetOperations,
    current_state_and_ledger,
    reset_request,
)
from tests.optimizer.state.optimizer_state_test_support import (
    FixedParameterSource,
    optimizer_configuration,
)
from tests.random_number_generation.initialization_authority_test_support import (
    initialization_record_for,
)

# D=2, F=3, L=1: update_cohort_ordinal of (0, i) is 2 + 0*(2+3) + 2 + i = 4 + i.
_VALID = forged_selection(0, 1, 5, 1)
_FIRST = forged_selection(0, 0, 4, 1)
_LAST = forged_selection(0, 2, 6, 1)

type _RequestTamper = Callable[[OptimizerResetMaterialRequest], object]


class WhenTheRequestIsTampered:
    @pytest.mark.parametrize(
        ("tamper", "expected_code"),
        [
            pytest.param(
                lambda request: {"selections": request.selections},
                ResetMaterialErrorCode.INVALID_REQUEST,
                id="foreign_request_type",
            ),
            pytest.param(
                lambda request: tampered_request(
                    request, configuration_identity="kamerton:configuration:2.0"
                ),
                ResetMaterialErrorCode.INVALID_REQUEST,
                id="unsupported_configuration_identity",
            ),
            pytest.param(
                lambda request: tampered_request(request, current_parameter_generation_id="17"),
                ResetMaterialErrorCode.INVALID_REQUEST,
                id="malformed_parameter_generation",
            ),
            pytest.param(
                lambda request: tampered_request(request, parameter_seed_identity=""),
                ResetMaterialErrorCode.INVALID_REQUEST,
                id="empty_seed_identity",
            ),
            pytest.param(
                lambda request: tampered_request(request, configuration_digest="11" * 32),
                ResetMaterialErrorCode.REQUEST_CONFIGURATION_MISMATCH,
                id="configuration_digest_of_another_configuration",
            ),
            pytest.param(
                lambda request: tampered_request(
                    request, initialization_lineage_identity_sha256="12" * 32
                ),
                ResetMaterialErrorCode.REQUEST_LINEAGE_MISMATCH,
                id="lineage_of_another_record",
            ),
            pytest.param(
                lambda request: tampered_request(
                    request, parameter_seed_identity="0x0000000000000001"
                ),
                ResetMaterialErrorCode.REQUEST_SEED_MISMATCH,
                id="seed_of_another_lineage",
            ),
            pytest.param(
                lambda request: tampered_request(request, prng_semantics_id="unknown_prng_law_a"),
                ResetMaterialErrorCode.REQUEST_PRNG_MISMATCH,
                id="prng_law_of_another_algorithm",
            ),
            pytest.param(
                lambda request: tampered_request(request, prng_semantics_id="6" * 64),
                ResetMaterialErrorCode.REQUEST_PRNG_MISMATCH,
                id="prng_digest_is_not_a_semantic_law",
            ),
            pytest.param(
                lambda request: tampered_request(request, selections=()),
                ResetMaterialErrorCode.INVALID_SELECTION,
                id="no_selections",
            ),
            pytest.param(
                lambda request: tampered_request(request, selections=[_VALID]),
                ResetMaterialErrorCode.INVALID_SELECTION,
                id="mutable_selection_list",
            ),
            pytest.param(
                lambda request: tampered_request(request, selections=((0, 1, 5, 1),)),
                ResetMaterialErrorCode.INVALID_SELECTION,
                id="untyped_selection",
            ),
            pytest.param(
                lambda request: tampered_request(request, selections=(_LAST, _FIRST)),
                ResetMaterialErrorCode.INVALID_SELECTION,
                id="unsorted_selections",
            ),
            pytest.param(
                lambda request: tampered_request(request, selections=(_VALID, _VALID)),
                ResetMaterialErrorCode.INVALID_SELECTION,
                id="duplicate_selection",
            ),
            pytest.param(
                lambda request: tampered_request(
                    request, selections=(forged_selection(1, 0, 11, 1),)
                ),
                ResetMaterialErrorCode.SELECTION_OUTSIDE_PLAN,
                id="wrong_block",
            ),
            pytest.param(
                lambda request: tampered_request(
                    request, selections=(forged_selection(-1, 0, 0, 1),)
                ),
                ResetMaterialErrorCode.SELECTION_OUTSIDE_PLAN,
                id="negative_block",
            ),
            pytest.param(
                lambda request: tampered_request(
                    request, selections=(forged_selection(0, 3, 7, 1),)
                ),
                ResetMaterialErrorCode.SELECTION_OUTSIDE_PLAN,
                id="out_of_range_neuron",
            ),
            pytest.param(
                lambda request: tampered_request(
                    request, selections=(forged_selection(0, True, 5, 1),)
                ),
                ResetMaterialErrorCode.SELECTION_OUTSIDE_PLAN,
                id="boolean_neuron",
            ),
            pytest.param(
                lambda request: tampered_request(
                    request, selections=(forged_selection(0, 1, 6, 1),)
                ),
                ResetMaterialErrorCode.SELECTION_COHORT_MISMATCH,
                id="neighbor_cohort_ordinal",
            ),
            pytest.param(
                lambda request: tampered_request(
                    request, selections=(forged_selection(0, 1, 5, 0),)
                ),
                ResetMaterialErrorCode.GENERATION_OUTSIDE_DOMAIN,
                id="zero_generation",
            ),
            pytest.param(
                lambda request: tampered_request(
                    request, selections=(forged_selection(0, 1, 5, 30_023_998),)
                ),
                ResetMaterialErrorCode.GENERATION_OUTSIDE_DOMAIN,
                id="prng001_next_generation",
            ),
            pytest.param(
                lambda request: tampered_request(
                    request, selections=(forged_selection(0, 1, 5, True),)
                ),
                ResetMaterialErrorCode.GENERATION_OUTSIDE_DOMAIN,
                id="boolean_generation",
            ),
        ],
    )
    def should_refuse_materialization_with_its_code_when_one_request_value_is_forged(
        self, tamper: _RequestTamper, expected_code: ResetMaterialErrorCode
    ) -> None:
        # Given: providers built from one valid authority and a request with one forged value
        fixture = provider_fixture()
        forged = tamper(fixture.request)
        provider = optimizer_reset_material_provider(authority=fixture.authority)
        oracle = canonical_optimizer_reset_material_provider(authority=fixture.authority)

        # When: both are asked to materialize the forged request
        with pytest.raises(ResetMaterialError) as captured:
            provider.materialize_reset_material(
                forged,  # type: ignore[arg-type]  # negative control: forged request
            )
        with pytest.raises(ORACLE_REFUSALS) as refused:
            oracle.materialize_reset_material(
                forged,  # type: ignore[arg-type]  # negative control: forged request
            )

        # Then: python_triton names the violated request rule and the oracle also refuses
        assert captured.value.code is expected_code
        assert refused.value is not None

    def should_sample_nothing_when_the_last_selection_is_refused(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: two valid selections followed by one outside the PRNG-001 generation domain
        fixture = provider_fixture()
        forged = tampered_request(
            fixture.request,
            selections=(_FIRST, _VALID, forged_selection(0, 2, 6, 30_023_998)),
        )
        calls: list[tuple[int, ...]] = []
        original: Callable[..., int] = NeuronResetNormalSampler.sample_bits

        def counted(sampler: NeuronResetNormalSampler, *arguments: int) -> int:
            calls.append(arguments)
            return original(sampler, *arguments)

        monkeypatch.setattr(NeuronResetNormalSampler, "sample_bits", counted)

        # When: the complete request is materialized
        with pytest.raises(ResetMaterialError) as captured:
            optimizer_reset_material_provider(
                authority=fixture.authority
            ).materialize_reset_material(forged)

        # Then: the complete action refuses before any selected slice draws a value
        assert captured.value.code is ResetMaterialErrorCode.GENERATION_OUTSIDE_DOMAIN
        assert calls == []


class WhenTheSeamConsumesAProviderOfAnotherLineage:
    def should_surface_the_provider_refusal_as_an_invalid_reset_artifact(self) -> None:
        # Given: Triton's unchanged reset transaction and a provider bound to another seed lineage
        configuration = optimizer_configuration(OptimizerVariant.ADAMW32)
        source = FixedParameterSource()
        current = current_state_and_ledger(configuration, source)
        request = reset_request(
            configuration, source.generation_id, current.neuron_reset_generation_ledger
        )
        foreign = optimizer_reset_material_provider(
            authority=authority(configuration, lineage_record(configuration, FIXTURE_SEED))
        )

        # When: optim.reset_state asks that provider for the current lineage's material
        with pytest.raises(OptimizerStateError) as captured:
            reset_state(
                configuration,
                source,
                current,
                request,
                OptimizerResetPorts(
                    initialization_record=initialization_record_for(configuration),
                    reset_material_provider=foreign,
                    device_operations=FixedResetOperations(),
                ),
            )

        # Then: the transaction refuses atomically and keeps Triton's provider reason as its cause
        assert captured.value.code is OptimizerStateErrorCode.INVALID_ARTIFACT
        cause = captured.value.__cause__
        assert isinstance(cause, ResetMaterialError)
        assert cause.code is ResetMaterialErrorCode.REQUEST_LINEAGE_MISMATCH
