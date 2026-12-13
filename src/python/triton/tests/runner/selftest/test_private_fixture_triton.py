"""Prepared focused actual-device fixture execution; no calibrated numerical verdict."""

from pathlib import Path

import pytest

from kamerton_triton.runner._ordinary_artifacts import FORWARD_RESOURCE_BUDGET
from kamerton_triton.runner.selftest._private_fixture_execution import (
    PrivateFixtureExecution,
    execute_private_fixtures,
)
from kamerton_triton.tensorpack import write_tensor_pack
from tests.runner.selftest.private_fixture_test_support import selected_execution
from tests.runner.selftest.test_private_fixture_execution_contract import (
    _current_projection_inputs,
)
from tests.runtime.device_observation_test_support import require_named_target

pytestmark = pytest.mark.rocm


def _retain_actual_outputs(root: Path, result: PrivateFixtureExecution) -> int:
    """Test-owned raw outputs, using the existing python_triton TensorPack writer where needed."""
    root.mkdir()
    count = 0
    for common in result.common:
        (root / f"{common.fixture_id}.actual").write_bytes(common.actual)
        count += 1
    for numerical in result.numerical:
        directory = root / numerical.fixture_id
        directory.mkdir()
        if numerical.actual_state_payloads:
            for role, payload in numerical.actual_state_payloads:
                (directory / role).write_bytes(payload)
                count += 1
        else:
            write_tensor_pack(
                tuple(row.actual for row in numerical.observations),
                directory / "observables.tpk",
                FORWARD_RESOURCE_BUDGET,
            )
            count += 1
    return count


class WhenCurrentFixturesExecuteOnTheNamedDevice:
    @pytest.mark.parametrize(
        "dtype",
        (
            pytest.param("fp32", id="fp32-native-fixtures"),
            pytest.param("bf16", id="bf16-native-fixtures"),
        ),
    )
    def should_execute_actual_graph_and_optimizer_paths_and_retain_complete_unqualified_results(
        self, dtype: str, tmp_path: Path
    ) -> None:
        # Given: the python_triton target and current authenticated fixture projection inputs.
        require_named_target("gfx1151")
        inputs = _current_projection_inputs()
        execution = selected_execution(dtype)

        # When: actual initialization, Triton graph and optimizer programs produce results.
        result = execute_private_fixtures(inputs, (execution,))
        retained_count = _retain_actual_outputs(tmp_path / "actual", result)

        # Then: exact common KATs close; numerical outputs remain explicitly unqualified.
        assert len(result.common) == 4
        assert retained_count == 37
        assert all(row.passed for row in result.common)
        assert len(result.numerical) == 9
        graph, *applies = result.numerical
        assert graph.fixture_id == "graph_case1a_forward_backward"
        assert len(graph.observations) == 17
        assert len(graph.source_artifact_sha256) == 4
        assert len(graph.unresolved_tolerances) == 2
        assert len(graph.actual_graph_payloads) == len(graph.expected_graph_payloads) == 2
        assert all(graph.actual_graph_payloads) and all(graph.expected_graph_payloads)
        assert len(applies) == 8
        for row in applies:
            assert row.resolved_execution == execution
            assert len(row.source_artifact_sha256) == 7
            assert row.observations
            assert set(dict(row.actual_state_payloads)) == {
                "parameters",
                "optimizer_state_tensorpack",
                "optimizer_state",
                "neuron_reset_ledger",
            }
            assert set(dict(row.actual_state_payloads)) == set(dict(row.expected_state_payloads))
            assert all(payload for _, payload in row.actual_state_payloads)
            assert row.parameter_generations is not None
            assert row.parameter_generations[0] != row.parameter_generations[1]
            assert len(row.unresolved_tolerances) == 1
        assert sum(len(row.unresolved_tolerances) for row in result.numerical) == 10
        assert all(
            tolerance.status == "no_evidence" and tolerance.unresolved_requirement_ids
            for row in result.numerical
            for tolerance in row.unresolved_tolerances
        )
