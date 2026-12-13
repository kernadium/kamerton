"""Source/admission/negative controls; no graph or optimizer device math is supplied here."""

from dataclasses import replace
from pathlib import Path
from typing import Never
from unittest.mock import patch

import pytest
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.runner.protocol.request_records import RequestedExecution

from kamerton_triton import data_type, engine, optimizer, random_number_generation
from kamerton_triton.configuration import AdmittedConfiguration
from kamerton_triton.data_type import ElementDataType, TensorView
from kamerton_triton.runner._selftest_roster import SELFTEST_INVENTORY_PATH
from kamerton_triton.runner.selftest import _private_common_fixtures, _private_optimizer_fixtures
from kamerton_triton.runner.selftest._private_common_fixtures import execute_common_fixture
from kamerton_triton.runner.selftest._private_fixture_comparisons import (
    graph_tolerance,
    observations,
    optimizer_tolerance,
)
from kamerton_triton.runner.selftest._private_fixture_execution import execute_private_fixtures
from kamerton_triton.runner.selftest._private_fixture_inputs import PrivateFixtureInputs
from kamerton_triton.runner.selftest._private_graph_fixture import execute_graph_fixture
from kamerton_triton.tensorpack import TensorRecord
from tests.runner.selftest.private_fixture_test_support import (
    DeviceMathReachedError,
    selected_execution,
    stand_at_cpu_storage,
)


def _current_projection_inputs() -> PrivateFixtureInputs:
    """Use the direct constructor without a roster bypass."""
    return PrivateFixtureInputs(Path(__file__).resolve().parents[6])


@pytest.fixture
def fixture_inputs() -> PrivateFixtureInputs:
    return PrivateFixtureInputs(Path(__file__).resolve().parents[6])


class WhenCommonProductionFixturesExecute:
    @pytest.mark.parametrize(
        "fixture_id",
        (
            pytest.param("dtype_scalar_conversion_kat", id="actual-scalar-rounding"),
            pytest.param("random_permutation_kat", id="actual-philox-facade"),
            pytest.param("normal_random_numbers_kat", id="actual-indexed-normal"),
        ),
    )
    def should_match_retained_bytes_when_existing_production_host_primitive_is_consumed(
        self, fixture_inputs: PrivateFixtureInputs, fixture_id: str
    ) -> None:
        # Given: authentic common vectors, without GPU standing or numerical substitutes.
        # When: the actual python_triton host primitive executes its retained vectors.
        run = execute_common_fixture(fixture_inputs, fixture_id, selected_execution())

        # Then: exact bytes match, with the consumed production primitive disclosed.
        assert run.passed and run.actual == run.expected
        assert run.production_primitive.startswith("kamerton_triton.")

    @pytest.mark.parametrize(
        ("fixture_id", "mutated_symbol"),
        (
            pytest.param(
                "dtype_scalar_conversion_kat", "convert_scalar", id="mutated-consumed-scalar"
            ),
            pytest.param(
                "random_permutation_kat", "philox4x32_10", id="mutated-consumed-permutation"
            ),
            pytest.param(
                "random_permutation_kat",
                "philox4x32_10_block",
                id="mutated-family-vectorized-permutation",
            ),
            pytest.param("normal_random_numbers_kat", "sample_bits", id="mutated-consumed-sampler"),
        ),
    )
    def should_detect_wrong_answer_when_consumed_production_primitive_is_mutated(
        self,
        monkeypatch: pytest.MonkeyPatch,
        fixture_inputs: PrivateFixtureInputs,
        fixture_id: str,
        mutated_symbol: str,
    ) -> None:
        # Given: a wrong answer at the production symbol, not an adjacent evaluator.
        if mutated_symbol == "convert_scalar":
            monkeypatch.setattr(data_type, "convert_scalar", lambda *_args: 0)
        elif mutated_symbol == "philox4x32_10":
            monkeypatch.setattr(
                random_number_generation,
                "philox4x32_10",
                lambda *_args: random_number_generation.PhiloxBlock(0, 0, 0, 0),
            )
        elif mutated_symbol == "philox4x32_10_block":
            monkeypatch.setattr(
                _private_common_fixtures, "philox4x32_10_block", lambda *_args: (0, 0, 0, 0)
            )
        else:
            monkeypatch.setattr(
                random_number_generation.StrictNormalSampler, "sample_bits", lambda *_args: 0
            )

        # When: private execution reaches that consumed primitive.
        run = execute_common_fixture(fixture_inputs, fixture_id, selected_execution())

        # Then: retained expected bytes stay authentic and the exact KAT fails.
        assert not run.passed and run.actual != run.expected

    def should_reach_owned_initializer_before_reading_any_expected_parameter_bytes(
        self, monkeypatch: pytest.MonkeyPatch, fixture_inputs: PrivateFixtureInputs
    ) -> None:
        # Given: CPU storage standing and a stop at actual engine.initialize.
        stand_at_cpu_storage(monkeypatch)
        # When: authentic configuration and seed reach the real operation boundary.
        with (
            patch.object(fixture_inputs, "read", wraps=fixture_inputs.read) as reads,
            patch.object(
                engine, "initialize", side_effect=DeviceMathReachedError("initialize")
            ) as call,
            pytest.raises(DeviceMathReachedError, match="initialize"),
        ):
            execute_common_fixture(fixture_inputs, "initialization_kat", selected_execution())

        # Then: no expected-parameter adoption or initializer/device success is claimed.
        assert call.call_count == 1
        assert all("expected" not in item.args[0].role for item in reads.call_args_list)


class WhenPrivateGraphReachesNativeComposition:
    @pytest.mark.parametrize(
        "dtype", ("fp32", "bf16"), ids=("fp32-owned-graph", "bf16-owned-graph")
    )
    def should_load_authentic_parameters_and_logical_source_before_actual_forward(
        self, monkeypatch: pytest.MonkeyPatch, fixture_inputs: PrivateFixtureInputs, dtype: str
    ) -> None:
        # Given: retained case inputs and explicit CPU storage standing only.
        stand_at_cpu_storage(monkeypatch)
        seen: list[tuple[AdmittedConfiguration, engine.ParameterRegistry, TensorView, str]] = []

        def stop(
            configuration: AdmittedConfiguration,
            parameters: engine.ParameterRegistry,
            source: TensorView,
            *,
            batch_identity: str,
        ) -> Never:
            seen.append((configuration, parameters, source, batch_identity))
            raise DeviceMathReachedError("forward")

        monkeypatch.setattr(engine, "forward", stop)
        # When: the private graph adapter reaches actual python_triton engine.forward.
        with (
            patch.object(fixture_inputs, "read", wraps=fixture_inputs.read) as reads,
            pytest.raises(DeviceMathReachedError, match="forward"),
        ):
            execute_graph_fixture(fixture_inputs, selected_execution(dtype))

        # Then: owners are real, but no graph math or expected output has executed.
        assert len(seen) == 1
        configuration, parameters, source, batch = seen[0]
        assert configuration.execution_configuration.compute_data_type.value == dtype
        assert source.descriptor.element_dtype is ElementDataType.FP32
        assert source.descriptor.shape_dimensions == (4, 64)
        assert len(parameters) == 12 and len(batch) == 64
        assert all("expected" not in item.args[0].role for item in reads.call_args_list)


@pytest.mark.parametrize("dtype", ("fp32", "bf16"), ids=("fp32-storage", "bf16-storage"))
@pytest.mark.parametrize("roster_id", ("2a", "3"), ids=("adamw32", "hybrid-q8"))
@pytest.mark.parametrize("index", (1, 2, 3, 4), ids=("apply01", "apply02", "apply03", "apply04"))
class WhenPrivateOptimizerReachesResidentApply:
    def should_restore_each_declared_start_and_gradient_without_expected_next_state(
        self,
        monkeypatch: pytest.MonkeyPatch,
        fixture_inputs: PrivateFixtureInputs,
        dtype: str,
        roster_id: str,
        index: int,
    ) -> None:
        # Given: one independent retained apply vector, without GPU numerical execution.
        stand_at_cpu_storage(monkeypatch)
        references = fixture_inputs.case_references(roster_id, dtype)
        configuration = fixture_inputs.configuration(
            references["configuration"], selected_execution(dtype)
        )
        seen: list[
            tuple[engine.ParameterRegistry, engine.GradientRegistry, optimizer.OptimizerState]
        ] = []

        def stop(
            _configuration: AdmittedConfiguration,
            parameters: engine.ParameterRegistry,
            gradients: engine.GradientRegistry,
            state: optimizer.OptimizerState,
            *,
            freeze_selection: optimizer.FreezeSelection,
        ) -> Never:
            assert freeze_selection is not None
            seen.append((parameters, gradients, state))
            raise DeviceMathReachedError("resident apply")

        monkeypatch.setattr(_private_optimizer_fixtures, "compose_optimizer_step", stop)
        # When: real storage restore reaches production resident optimizer composition.
        with (
            patch.object(fixture_inputs, "read", wraps=fixture_inputs.read) as reads,
            pytest.raises(DeviceMathReachedError, match="resident apply"),
        ):
            _private_optimizer_fixtures._apply_vector(
                fixture_inputs, configuration, references, f"apply{index:02d}"
            )

        # Then: authentic generation/counter/FP32 owners are supplied, never expected next.
        assert len(seen) == 1
        parameters, gradients, state = seen[0]
        assert state.cohort_ages.update_count == index - 1
        assert state.parameter_generation_id == parameters.parameter_generation_id
        assert gradients.source_parameter_generation_id == parameters.parameter_generation_id
        assert len(gradients) == len(parameters)
        assert all(
            item.tensor_view.descriptor.element_dtype is ElementDataType.FP32 for item in gradients
        )
        assert not any("_next_" in item.args[0].role for item in reads.call_args_list)


class WhenPrivateAdmissionAndComparisonAreProtected:
    @pytest.mark.parametrize(
        "selection",
        (
            pytest.param((), id="empty-selection"),
            pytest.param((selected_execution(), selected_execution()), id="duplicate-selection"),
            pytest.param(
                (replace(selected_execution(), device_id="cpu0"),), id="unregistered-selection"
            ),
        ),
    )
    def should_refuse_invalid_selection_before_any_product_work(
        self, fixture_inputs: PrivateFixtureInputs, selection: tuple[RequestedExecution, ...]
    ) -> None:
        # Given: an invalid selection, without a new public route or roster decision.
        # When: the private composition admits complete existing records first.
        with (
            patch.object(engine, "initialize") as initializer,
            pytest.raises(ValueError, match="existing"),
        ):
            execute_private_fixtures(fixture_inputs, selection)

        # Then: no engine initialization or public report is invented.
        assert initializer.call_count == 0

    def should_refuse_tampered_inventory_before_any_fixture_is_selected(
        self, fixture_inputs: PrivateFixtureInputs, tmp_path: Path
    ) -> None:
        # Given: an otherwise exact inventory with one changed byte in a test-owned copy.
        payload = (fixture_inputs.repository_root / SELFTEST_INVENTORY_PATH).read_bytes()
        path = tmp_path / SELFTEST_INVENTORY_PATH
        path.parent.mkdir(parents=True)
        path.write_bytes(payload[:-1] + bytes([payload[-1] ^ 1]))

        # When: the current manifest decoder refuses the malformed closing JSON byte.
        with pytest.raises(
            CanonicalReferenceError,
            match="selftest fixture manifest JSON or field values are invalid",
        ):
            PrivateFixtureInputs(tmp_path)

        # Then: no result directory or ordinary report exists.
        assert not (tmp_path / "private-selftest-unused").exists()

    def should_keep_unproved_tolerances_open_when_current_assets_retain_analytic_r1_generation(
        self,
    ) -> None:
        # Given: actual current fixture bytes whose analytic r1 assets do not prove route envelopes.
        fixture_inputs = _current_projection_inputs()
        references = fixture_inputs.case_references("1a", "fp32")
        # When: the existing resolver receives no invented elementary-route binding.
        unresolved = [
            graph_tolerance(fixture_inputs, references[f"phase01_{phase}_tolerance"])
            for phase in ("forward", "backward")
        ]
        for roster_id in ("2a", "3"):
            references = fixture_inputs.case_references(roster_id, "fp32")
            unresolved.extend(
                optimizer_tolerance(
                    fixture_inputs, references[f"apply{index:02d}_optimizer_tolerance"]
                )
                for index in range(1, 5)
            )

        # Then: all ten slots remain NoEvidence, never a manufactured numerical PASS.
        assert len(unresolved) == 10
        assert all(
            row.status == "no_evidence" and row.unresolved_requirement_ids for row in unresolved
        )

    def should_distinguish_byte_diagnostic_from_observable_role_closure(self) -> None:
        # Given: equal shape/dtype records with different values and an omitted role.
        expected = (TensorRecord("value", ElementDataType.FP32, (1,), b"\x00" * 4),)
        actual = (replace(expected[0], payload=b"\x00\x00\x80\x3f"),)

        # When: private comparison joins roles and rejects missing actual output.
        joined = observations(actual, expected)
        with pytest.raises(ValueError, match="roles"):
            observations((), expected)

        # Then: role closure is checked, but differing bytes do not become tolerance PASS.
        assert not joined[0].exact_bytes_equal
