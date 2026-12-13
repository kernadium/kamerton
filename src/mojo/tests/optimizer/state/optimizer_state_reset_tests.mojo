"""BDD tests for atomic authenticated optimizer-state reset on ModelTrainer."""

from std.collections import List
from std.testing import assert_equal, TestSuite

from kamerton_mojo.optimizer import (
    OptimizerMomentKind,
    OptimizerResetCoordinate,
    OptimizerResetRequest,
)
from tests.graph.graph_forward_support import _model
from tests.optimizer.reset.optimizer_reset_action_support import (
    _assert_reset_outcome_authorities,
    _assert_reset_payload_and_parameters,
    _execute_cpu_reset,
    _read_reset_outcome,
    _refusal,
    _reset_configuration_sha256,
)
from tests.optimizer.reset.optimizer_reset_evidence_support import (
    _fresh_hybrid_reset_state,
)
from tests.optimizer.reset.optimizer_reset_state_support import (
    _FAULT_NONE,
    _FAULT_NONFINITE,
    _FAULT_PROVIDER,
    _FAULT_ROUTE,
    _PRNG_SEMANTICS_ID,
    _UNKNOWN_PRNG_TOKEN,
    _coordinate,
    _current,
    _request,
    _small_model,
)
from tests.optimizer.state.optimizer_state_create_support import (
    _optimizer_configuration,
    _source,
)


def test_should_publish_complete_candidate_when_adamw32_reset_authenticates() raises:
    # Given: Nonfresh AdamW32 state and one explicit authenticated reset action.
    var model = _small_model()
    var source = _source(model)
    var configuration = _optimizer_configuration("adamw32")
    var cfg_sha = _reset_configuration_sha256(model, configuration)
    var current = _current(model, source, configuration)
    var coordinates = _coordinate()
    var request = _request(model, source, current, coordinates, cfg_sha)
    # When: ModelTrainer builds the complete parameter/state/ledger/event atom.
    var outcome = _execute_cpu_reset(
        model, configuration, source, current, request
    )
    # Then: Exactly the selected cohort resets and all authorities advance once.
    var observed = _read_reset_outcome(outcome)
    _assert_reset_outcome_authorities(outcome, observed)
    _assert_reset_payload_and_parameters(outcome, observed, source)


def test_should_refuse_invalid_authority_selection_and_generation_atomically_when_authenticating_mutated_reset_inputs() raises:
    # Given: Valid state plus forged authority, duplicate selection, and exhausted age.
    var model = _small_model()
    var source = _source(model)
    var configuration = _optimizer_configuration("adamw32")
    var cfg_sha = _reset_configuration_sha256(model, configuration)
    var current = _current(model, source, configuration)
    var forged = _request(
        model,
        source,
        current,
        _coordinate(),
        "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee",
    )
    var duplicate_coordinates = _coordinate()
    duplicate_coordinates.append(
        OptimizerResetCoordinate(_block_number=0, _intermediate_index=1)
    )
    var duplicate = _request(
        model, source, current, duplicate_coordinates, cfg_sha
    )
    var exhausted_current = _current(
        model, source, configuration, UInt32(30023997)
    )
    var exhausted = _request(
        model, source, exhausted_current, _coordinate(), cfg_sha
    )
    # When: Each malformed action reaches the reset preflight.
    var authority = _refusal(
        model, configuration, source, current, forged, _FAULT_NONE
    )
    var selection = _refusal(
        model, configuration, source, current, duplicate, _FAULT_NONE
    )
    var generation = _refusal(
        model,
        configuration,
        source,
        exhausted_current,
        exhausted,
        _FAULT_NONE,
    )
    # Then: Stable refusals escape before any successor is published.
    assert_equal(authority, "invalid_reset_authority")
    assert_equal(selection, "invalid_reset_selection")
    assert_equal(generation, "reset_generation_exhausted")


def test_should_refuse_provider_failures_without_publication_when_reset_material_refuses() raises:
    # Given: Exact current state with forged-route and nonfinite material ports.
    var model = _small_model()
    var source = _source(model)
    var configuration = _optimizer_configuration("adamw32")
    var cfg_sha = _reset_configuration_sha256(model, configuration)
    var current = _current(model, source, configuration)
    var route_request = _request(model, source, current, _coordinate(), cfg_sha)
    var finite_request = _request(
        model, source, current, _coordinate(), cfg_sha
    )
    # When: Provider authentication refuses forged route or nonfinite material.
    var route = _refusal(
        model, configuration, source, current, route_request, _FAULT_ROUTE
    )
    var nonfinite = _refusal(
        model, configuration, source, current, finite_request, _FAULT_NONFINITE
    )
    # Then: No partial result escapes and the borrowed source stays unchanged.
    assert_equal(route, "invalid_reset_material")
    assert_equal(nonfinite, "invalid_reset_material")


def test_should_reset_hybrid_intersecting_blocks_once_and_retain_receipt_when_applying_a_selected_hybrid_slice() raises:
    # Given: Nonfresh eligible matrices and a reset row/column crossing q8 blocks.
    var model = _model(
        input_width=64, model_width=64, intermediate_width=64, output_width=64
    )
    var source = _source(model)
    var configuration = _optimizer_configuration("hybrid_blockwise_adamw8bit")
    var cfg_sha = _reset_configuration_sha256(model, configuration)
    var current = _current(model, source, configuration)
    var request = _request(model, source, current, _coordinate(), cfg_sha)
    # When: ModelTrainer applies the authenticated row/column slice and publishes state.
    var outcome = _execute_cpu_reset(
        model, configuration, source, current, request
    )
    var up: List[UInt8]
    var down: List[UInt8]
    var scales: List[UInt32]
    var selected_product: UInt32
    var peer_product: UInt32
    try:
        ref step = outcome.state_and_ledger
        ref moments = step._optimizer_state
        up = moments.moment_q8_codes_at(UInt64(2), OptimizerMomentKind.first)
        down = moments.moment_q8_codes_at(UInt64(4), OptimizerMomentKind.first)
        scales = moments.moment_q8_scale_bits_at(
            UInt64(2), OptimizerMomentKind.first
        )
        selected_product = step.cohort_product_bits_at(
            OptimizerMomentKind.first, UInt64(129)
        )
        peer_product = step.cohort_product_bits_at(
            OptimizerMomentKind.first, UInt64(128)
        )
    except error:
        raise Error("unexpected_hybrid_reset_read:" + error.identifier())
    # Then: Only selected logical moments clear; peers and untouched block bytes persist.
    for index in range(len(up)):
        assert_equal(
            up[index], UInt8(127) if index >= 64 and index < 128 else UInt8(255)
        )
        assert_equal(down[index], UInt8(127) if index % 64 == 1 else UInt8(255))
    for scale in scales:
        assert_equal(scale, UInt32(0x3F000000))
    assert_equal(selected_product, UInt32(0x3F800000))
    assert_equal(peer_product, UInt32(0x3F000000))
    assert_equal(outcome.state_and_ledger.update_count(), UInt64(73))


def test_should_route_hybrid_reset_to_authenticated_material_provider_when_constructing_hybrid_reset_evidence() raises:
    # Given: Genuine fresh hybrid-q8 state, valid continuity, and explicit selection.
    var setup = _fresh_hybrid_reset_state()
    var cfg_sha = _reset_configuration_sha256(setup.model, setup.configuration)
    var request = _request(
        setup.model, setup.source, setup.current, _coordinate(), cfg_sha
    )
    # When: Reset reaches the ordinary material authentication boundary.
    var observed = _refusal(
        setup.model,
        setup.configuration,
        setup.source,
        setup.current,
        request,
        _FAULT_PROVIDER,
    )
    # Then: Hybrid uses the same atomic provider refusal, not a storage refusal.
    assert_equal(observed, "reset_material_provider_refused")


def test_should_refuse_raw_digest_prng_authority_for_a_new_reset_when_new_reset_inputs_bind_a_raw_digest() raises:
    # Given: Current semantic reset authority and a raw hex digest token.
    var model = _small_model()
    var source = _source(model)
    var configuration = _optimizer_configuration("adamw32")
    var cfg_sha = _reset_configuration_sha256(model, configuration)
    var current = _current(model, source, configuration)
    var coordinates = _coordinate()
    var request = _request(model, source, current, coordinates, cfg_sha)
    var authorities = request.authorities()
    assert_equal(authorities.prng_semantics_id(), _PRNG_SEMANTICS_ID)
    authorities._prng_semantics_id = _UNKNOWN_PRNG_TOKEN
    var raw_digest = OptimizerResetRequest(
        coordinates, request.generation_ledger_payload(), authorities^
    )
    var generation = current.parameter_generation_id()
    # When: A new reset attempts to use the digest as a semantic law identity.
    var refusal = _refusal(
        model, configuration, source, current, raw_digest, _FAULT_NONE
    )
    # Then: The new reset action is refused atomically without mutating state.
    assert_equal(refusal, "invalid_reset_authority")
    assert_equal(current.parameter_generation_id(), generation)
    assert_equal(current.update_count(), UInt64(73))


def test_should_refuse_reset_when_separate_initialization_seed_does_not_join() raises:
    # Given: An admitted seed-zero request and a distinct already-typed seed input.
    var model = _small_model()
    var source = _source(model)
    var configuration = _optimizer_configuration("adamw32")
    var cfg_sha = _reset_configuration_sha256(model, configuration)
    var current = _current(model, source, configuration)
    var request = _request(model, source, current, _coordinate(), cfg_sha)
    var generation = current.parameter_generation_id()
    # When: Reset admission compares the request lineage seed to the separate input.
    var refusal = _refusal(
        model,
        configuration,
        source,
        current,
        request,
        _FAULT_NONE,
        initialization_seed=1,
    )
    # Then: No material or owner mutation is authorized by a model-implied seed.
    assert_equal(refusal, "invalid_reset_authority")
    assert_equal(current.parameter_generation_id(), generation)
    assert_equal(current.update_count(), UInt64(73))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
