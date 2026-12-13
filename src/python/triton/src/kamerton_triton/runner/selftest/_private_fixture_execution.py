"""Private caller-selected Triton fixture composition; no public selftest dispatcher or codec."""

from dataclasses import dataclass

from kamerton_canonical.runner.protocol.request_records import RequestedExecution

from ._private_common_fixtures import execute_common_fixture
from ._private_fixture_comparisons import require_current_selftest_policy
from ._private_fixture_inputs import PrivateFixtureInputs, require_fixture_execution
from ._private_fixture_records import KnownAnswerRun, NumericalFixtureRun
from ._private_graph_fixture import execute_graph_fixture
from ._private_optimizer_fixtures import execute_optimizer_fixtures


@dataclass(frozen=True, slots=True)
class PrivateFixtureExecution:
    common: tuple[KnownAnswerRun, ...]
    numerical: tuple[NumericalFixtureRun, ...]


def execute_private_fixtures(
    inputs: PrivateFixtureInputs, executions: tuple[RequestedExecution, ...]
) -> PrivateFixtureExecution:
    if not executions or len(set(executions)) != len(executions):
        raise ValueError(
            "private python_triton fixture selection must contain unique existing routes"
        )
    for execution in executions:
        require_fixture_execution(execution)
    require_current_selftest_policy()
    common = tuple(
        execute_common_fixture(inputs, row["fixture_id"], executions[0])
        for row in inputs.inventory["common_rows"]
    )
    numerical = []
    for execution in executions:
        numerical.append(execute_graph_fixture(inputs, execution))
        for roster_id in ("2a", "3"):
            numerical.extend(execute_optimizer_fixtures(inputs, execution, roster_id))
    return PrivateFixtureExecution(common, tuple(numerical))
