"""Test-only whole-command budgets leave worker execution deadlines unchanged."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
from benchmark_support import LOAD_SAFE_SUBPROCESS_TIMEOUT_SECONDS, run_benchmark_command

_CAMPAIGN_TIMEOUT_SECONDS = 300


@pytest.mark.parametrize(
    "campaign", [pytest.param(False, id="default"), pytest.param(True, id="campaign")]
)
def test_should_forward_only_selected_budget_when_successful_command_is_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, campaign: bool
) -> None:
    # Given: an intercepted successful command with explicit cwd/environment.
    observations: list[tuple[list[str], dict[str, object]]] = []

    def run(command: list[str], **options: object) -> subprocess.CompletedProcess[bytes]:
        observations.append((command, options))
        return subprocess.CompletedProcess(command, 0, b'{"status":"success"}', b"")

    monkeypatch.setattr(subprocess, "run", run)
    command, environment = ["test-command"], {"TEST_ONLY": "value"}
    # When: a campaign opts in, or an ordinary caller retains the default.
    result = (
        run_benchmark_command(
            command, tmp_path, environment, timeout_seconds=_CAMPAIGN_TIMEOUT_SECONDS
        )
        if campaign
        else run_benchmark_command(command, tmp_path, environment)
    )
    # Then: only the finite command budget differs; capture and failure checking remain intact.
    assert result == {"status": "success"}
    assert observations == [
        (
            command,
            {
                "cwd": tmp_path,
                "env": environment,
                "check": False,
                "capture_output": True,
                "timeout": (
                    _CAMPAIGN_TIMEOUT_SECONDS if campaign else LOAD_SAFE_SUBPROCESS_TIMEOUT_SECONDS
                ),
            },
        )
    ]


def test_should_propagate_timeout_when_campaign_command_exceeds_selected_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a campaign command that exceeds its finite test-only budget.
    failure = subprocess.TimeoutExpired(["test-command"], _CAMPAIGN_TIMEOUT_SECONDS)

    def run(_command: list[str], **options: object) -> subprocess.CompletedProcess[bytes]:
        assert options["timeout"] == _CAMPAIGN_TIMEOUT_SECONDS
        raise failure

    monkeypatch.setattr(subprocess, "run", run)
    # When: the helper runs that command rather than retrying or accepting partial output.
    with pytest.raises(subprocess.TimeoutExpired) as caught:
        run_benchmark_command(
            ["test-command"], tmp_path, {}, timeout_seconds=_CAMPAIGN_TIMEOUT_SECONDS
        )
    # Then: the actual timeout remains the caller-visible failure.
    assert caught.value is failure
