"""SCEN-001 finite-roster and ordinary-fixture generation checks."""

from dataclasses import replace
from typing import cast

import numpy as np
import pytest

from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.random_number_generation import (
    binary32_bits,
    construct_stream,
    generate_words,
    uniform_fraction,
)
from kamerton_canonical.runner.scenarios.scenario_generation import (
    SCENARIO_DEFINITIONS,
    generate_centered_unit_rows,
    materialize_fixture,
    materialize_scenario_fixture,
    scenario_definition,
)

_INTERIOR_BLOCK_COUNT = 3  # SCEN-001: first, middle and last block positions.


class WhenTheScenarioRosterIsInspected:
    def should_cover_an_interior_block_without_changing_the_paired_cases(self) -> None:
        # Given: The approved unpaired three-block training replacement.
        replacement = scenario_definition("2a")
        # When: Every other roster row retains its previous model and lifecycle selection.
        other_counts = tuple(
            definition.graph_configuration.block_count
            for definition in SCENARIO_DEFINITIONS
            if definition.roster_id != "2a"
        )
        # Then: Only 2a gains a middle block; no sixteen-block qualification is implied.
        assert replacement.graph_configuration.block_count == _INTERIOR_BLOCK_COUNT
        assert other_counts == (2, 2, 2, 2, 2, 1)
        assert replacement.optimizer_variant == "adamw32"
        assert replacement.workload_configuration.loss_identity == "mean_squared_error"

    def should_match_the_complete_finite_order_and_golden_policy(self) -> None:
        # Given: the exact SCEN-001 roster is materialized at import time

        # When: identities and golden-bearing dispositions are observed
        identities = tuple(definition.roster_id for definition in SCENARIO_DEFINITIONS)
        golden_bearing = tuple(definition.golden_bearing for definition in SCENARIO_DEFINITIONS)

        # Then: six golden rows precede the one goldenless dispatch hedge
        assert identities == ("1a", "1b", "1-adv", "2a", "2b", "3", "4")
        assert golden_bearing == (True, True, True, True, True, True, False)

    @pytest.mark.parametrize(
        "unknown",
        ("", "1A", "5", None),
        ids=("empty", "wrong-case", "outside-roster", "none"),
    )
    def should_refuse_an_identity_outside_the_closed_roster(self, unknown: object) -> None:
        # Given: a value has no exact SCEN-001 roster identity

        # When: the definition is requested
        # Then: the generator never guesses, normalizes, or defaults it
        with pytest.raises(CanonicalReferenceError, match="roster_id"):
            scenario_definition(cast(str, unknown))


class WhenOrdinaryScenarioFixturesAreMaterialized:
    def should_reuse_only_the_protected_input_and_target_addresses(self) -> None:
        # Given: the two deliberately paired benign/training rows

        # When: their ordinary fixtures are materialized independently
        benign_mse = materialize_scenario_fixture("1a")
        benign_cross_entropy = materialize_scenario_fixture("1b")
        adamw32_cross_entropy = materialize_scenario_fixture("2b")
        hybrid_cross_entropy = materialize_scenario_fixture("3")

        # Then: 1b shares only input bytes while row 3 shares both logical fixtures
        assert benign_mse.input_data.tobytes() == benign_cross_entropy.input_data.tobytes()
        assert benign_mse.target.dtype == np.dtype(np.float32)
        assert benign_cross_entropy.target.dtype == np.dtype(np.uint32)
        assert (
            adamw32_cross_entropy.input_data.tobytes() == hybrid_cross_entropy.input_data.tobytes()
        )
        assert adamw32_cross_entropy.target.tobytes() == hybrid_cross_entropy.target.tobytes()

    def should_apply_the_exact_centered_unit_and_integer_label_mappings(self) -> None:
        # Given: the first generated MSE and cross-entropy fixtures

        # When: their first values are inspected
        mean_squared_error = materialize_scenario_fixture("1a")
        cross_entropy = materialize_scenario_fixture("1b")

        # Then: exact binary32 and uint32 KATs pin traversal and conversion
        expected_input_bits = 0x3F0D_01BE
        expected_target_bits = 0xBE1D_FD78
        assert binary32_bits(float(mean_squared_error.input_data[0, 0])) == expected_input_bits
        assert binary32_bits(float(mean_squared_error.target[0, 0])) == expected_target_bits
        assert tuple(int(value) for value in cross_entropy.target) == (51, 53, 43, 1)

    def should_materialize_the_goldenless_dispatch_hedge_without_promoting_it(self) -> None:
        # Given: the one internal above-dispatch-threshold roster row

        # When: its logical fixture is generated
        fixture = materialize_scenario_fixture("4")

        # Then: the shapes are exact and its policy remains explicitly goldenless
        assert fixture.input_data.shape == (64, 32)
        assert fixture.target.shape == (64,)
        assert fixture.definition.golden_bearing is False

    def should_refuse_to_fabricate_the_content_addressed_adversarial_fixture(self) -> None:
        # Given: the hostile case owns external authenticated raw bytes

        # When: ordinary PRNG materialization is requested
        # Then: no replacement fixture is silently generated
        with pytest.raises(CanonicalReferenceError, match="content-addressed raw artifacts"):
            materialize_scenario_fixture("1-adv")

    def should_generate_only_operands_when_an_explicit_diagnostic_definition_is_supplied(
        self,
    ) -> None:
        # Given: an unregistered shape using the existing input/target generator and seed.
        original = scenario_definition("2a")
        definition = replace(
            original,
            roster_id="diagnostic_network_1",
            golden_bearing=False,
            graph_configuration=replace(
                original.graph_configuration,
                input_width=32,
                model_width=512,
                intermediate_width=1376,
                block_count=4,
                output_width=1,
                output_bias=False,
            ),
            workload_configuration=replace(original.workload_configuration, batch_size=1),
        )
        # When: the input-only owner receives an explicit definition, without registering it.
        fixture = materialize_fixture(definition)
        # Then: no installed roster identity or golden capability is manufactured.
        assert fixture.input_data.shape == (1, 32) and fixture.target.shape == (1, 1)
        assert fixture.definition is definition and definition.golden_bearing is False
        assert definition not in SCENARIO_DEFINITIONS
        with pytest.raises(CanonicalReferenceError, match="outside the SCEN-001 roster"):
            materialize_scenario_fixture(definition.roster_id)

    def should_match_scalar_prng_bit_for_bit_across_small_and_largest_training_cases(self) -> None:
        # Given: registered 2a input/target streams and scalar PRNG-001 reference conversion
        scenario_2a = scenario_definition("2a")
        seed = scenario_2a.initialization_input.parameter_seed
        assert scenario_2a.input_stream_id is not None and scenario_2a.target_stream_id is not None

        def scalar_centered(stream_id: int, word_offset: int, word_count: int) -> bytes:
            stream = construct_stream(stream_id=stream_id, seed=seed)
            words = generate_words(stream, word_offset=word_offset, word_count=word_count)
            arr = np.fromiter(
                (
                    np.float32(np.float32(2.0) * np.float32(uniform_fraction(word)))
                    - np.float32(1.0)
                    for word in words
                ),
                dtype=np.float32,
                count=word_count,
            )
            return arr.tobytes(order="C")

        # When: generating empty, non-4-aligned, and the largest 32 MiB training case (252,928 rows)
        empty = generate_centered_unit_rows(
            stream_id=scenario_2a.input_stream_id, seed=seed, row_count=0, width=32
        )
        odd = generate_centered_unit_rows(
            stream_id=scenario_2a.input_stream_id, seed=seed, row_count=7, width=5
        )
        # 247 batches x 1,024 = 252,928 rows is the maximum 2a example count fitting 32 MiB.
        largest_rows = 252_928
        largest_width = 32
        largest_inputs = generate_centered_unit_rows(
            stream_id=scenario_2a.input_stream_id,
            seed=seed,
            row_count=largest_rows,
            width=largest_width,
        )
        largest_targets = generate_centered_unit_rows(
            stream_id=scenario_2a.target_stream_id,
            seed=seed,
            row_count=largest_rows,
            width=1,
        )

        # Then: empty/odd shapes, all 252,928 targets, and 5 input windows incl. exact tail match
        assert empty.shape == (0, 32) and empty.dtype == np.float32
        assert odd.tobytes(order="C") == scalar_centered(scenario_2a.input_stream_id, 0, 35)
        assert largest_inputs.shape == (largest_rows, largest_width)
        assert largest_targets.tobytes(order="C") == scalar_centered(
            scenario_2a.target_stream_id, 0, largest_rows
        )
        flat_inputs = largest_inputs.reshape(-1)
        total_words = largest_rows * largest_width
        window = 2048
        for offset in (
            0,
            total_words // 4 - 3,
            total_words // 2 - 1,
            (3 * total_words) // 4 + 1,
            total_words - window,
        ):
            assert flat_inputs[offset : offset + window].tobytes(order="C") == scalar_centered(
                scenario_2a.input_stream_id, offset, window
            )
        with pytest.raises(CanonicalReferenceError, match="non-negative integers"):
            generate_centered_unit_rows(
                stream_id=scenario_2a.input_stream_id, seed=seed, row_count=-1, width=32
            )
