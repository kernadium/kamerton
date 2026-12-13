"""A launched test command prints per-test times where its runner can do so cheaply."""

from __future__ import annotations

import pytest
from kamerton_quality.gate_registry import timed_test_command

_PYTEST = (".venv/bin/python", "-m", "pytest", "-p", "no:cacheprovider", "-ra", "tests")
_DOTNET = ("dotnet", "test", "A.Tests.csproj", "--no-build", "-nodeReuse:false")


def test_should_list_the_slowest_tests_when_a_pytest_command_is_launched() -> None:
    # Given: a registered pytest command.
    # When: it is prepared for launching.
    launched = timed_test_command(_PYTEST)
    # Then: pytest's duration option follows the runner name and nothing else changes.
    assert launched == (".venv/bin/python", "-m", "pytest", "--durations=20", *_PYTEST[3:])
    assert [part for part in launched if part != "--durations=20"] == list(_PYTEST)


@pytest.mark.parametrize(
    "command",
    (
        pytest.param(_DOTNET, id="plain"),
        pytest.param(("env", "-i", *_DOTNET), id="behind-env"),
        pytest.param(("/usr/bin/dotnet", *_DOTNET[1:]), id="path-qualified"),
    ),
)
def test_should_log_every_test_with_its_time_when_a_dotnet_test_command_is_launched(
    command: tuple[str, ...],
) -> None:
    # Given: a registered dotnet test command, plain, behind an env prefix or by full path.
    # When: it is prepared for launching.
    launched = timed_test_command(command)
    # Then: the console logger at normal verbosity is appended and the rest is unchanged.
    assert launched == (*command, "--logger", "console;verbosity=normal")


@pytest.mark.parametrize(
    "command",
    (
        pytest.param(("cargo", "test", "-p", "kamerton-optimized", "--all-targets"), id="cargo"),
        pytest.param(("ctest", "--test-dir", "build/cpp-hip/gate-host-release"), id="ctest"),
        pytest.param(
            ("julia", "--project=src/julia/Kamerton", "src/julia/Kamerton/test/shared_runtests.jl"),
            id="julia",
        ),
        pytest.param(("make", "-f", "src/mojo/Makefile", "test-mojo-gates"), id="mojo"),
        pytest.param(
            ("node", "--test", "tools/quality/tests/docs_site/interactions/search.test.mjs"),
            id="node",
        ),
    ),
)
def test_should_leave_a_command_alone_when_its_runner_prints_times_or_cannot(
    command: tuple[str, ...],
) -> None:
    # Given: a registered test command of another runner.
    # When: it is prepared for launching.
    launched = timed_test_command(command)
    # Then: it is launched exactly as registered.
    assert launched == command
