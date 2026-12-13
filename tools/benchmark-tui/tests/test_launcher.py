"""The source-tree launcher uses the selected checkout and a normal audit label."""

from __future__ import annotations

import getpass
import sys
from pathlib import Path

import pytest
from kamerton_benchmark_tui import launcher
from kamerton_benchmark_tui.machine_interface.subprocess_transport import SubprocessTransport
from kamerton_benchmark_tui.textual_frontend.app import BenchmarkApp


def test_should_use_the_os_username_when_no_actor_override_is_supplied(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a normal, non-personal OS account label.
    monkeypatch.setattr(getpass, "getuser", lambda: "operator")

    # When: the launcher parses its default command line.
    arguments = launcher.build_parser().parse_args([])

    # Then: it uses that label without inventing authentication.
    assert arguments.actor == "operator"


@pytest.mark.parametrize(
    "prefix",
    [
        pytest.param(None, id="checkout-default"),
        pytest.param("python -m fake_harness", id="override"),
    ],
)
def test_should_bind_the_selected_repository_when_the_app_is_started(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    prefix: str | None,
) -> None:
    # Given: an app run seam that captures startup without opening a terminal.
    apps: list[BenchmarkApp] = []

    def capture(app: BenchmarkApp) -> None:
        apps.append(app)

    monkeypatch.setattr(BenchmarkApp, "run", capture)
    command = [] if prefix is None else ["--harness-command", prefix]

    # When: the source-tree launcher is invoked from another directory.
    status = launcher.main(["--repository-root", str(tmp_path), "--actor", "operator", *command])

    # Then: its default command uses this interpreter and the selected checkout's CLI path.
    assert status == 0
    assert len(apps) == 1
    client = apps[0].client
    assert client.actor == "operator"
    transport = client._transport
    assert isinstance(transport, SubprocessTransport)
    assert transport._working_directory == tmp_path
    harness_path = f"{tmp_path / 'tools/test-harness/src'}:{tmp_path / 'canonical-reference/src'}"
    expected = (
        [
            "env",
            f"PYTHONPATH={harness_path}",
            sys.executable,
            "-B",
            "-m",
            "kamerton_benchmark",
        ]
        if prefix is None
        else ["python", "-m", "fake_harness"]
    )
    assert transport._prefix == expected
