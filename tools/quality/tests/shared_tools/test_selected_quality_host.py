"""A process is the selected checkout's quality host only with that checkout's code and .venv."""

from __future__ import annotations

from pathlib import Path
from typing import Any, NoReturn

import pytest
from kamerton_build import cli, execution, shared_tools
from kamerton_build.registry import BuildError, Registry

from tools.quality.tests.build_frontdoor.build_frontdoor_support import repository


def _checkouts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, running: str) -> Path:
    """Checkouts A and B whose .venv locators name one shared environment, the running one."""
    shared = tmp_path / "shared-tools/python-quality/environment"
    shared.mkdir(parents=True)
    for name in ("A", "B"):
        (tmp_path / name).mkdir(exist_ok=True)
        (tmp_path / name / ".venv").symlink_to(shared, target_is_directory=True)
    monkeypatch.setattr("sys.prefix", str(shared))
    monkeypatch.setattr(shared_tools, "CHECKOUT_ROOT", (tmp_path / running).resolve())
    return tmp_path / "B"


@pytest.mark.parametrize(
    ("running", "selected"),
    (
        pytest.param("B", True, id="selected-checkout-code"),
        pytest.param("A", False, id="other-checkout-code"),
    ),
)
def test_should_count_as_the_selected_host_only_when_its_own_code_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, running: str, selected: bool
) -> None:
    # Given: two checkouts sharing one environment, with one checkout's code running.
    root = _checkouts(tmp_path, monkeypatch, running)
    # When: the front door asks whether it is checkout B's quality host.
    observed = execution.selected_quality_host(root)
    # Then: the shared interpreter matches both, so only the running code decides.
    assert observed is selected


def test_should_not_count_as_the_selected_host_when_another_interpreter_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: checkout B's own code, but an interpreter outside its environment.
    root = _checkouts(tmp_path, monkeypatch, "B")
    monkeypatch.setattr("sys.prefix", str(tmp_path / "system-python"))
    # When: the front door asks whether it is checkout B's quality host.
    observed = execution.selected_quality_host(root)
    # Then: it is not, as before the shared environments.
    assert observed is False


@pytest.mark.parametrize(
    ("running", "reentered"),
    (
        pytest.param("A", True, id="other-checkout-code-reenters"),
        pytest.param("B", False, id="selected-checkout-code-runs-in-process"),
    ),
)
def test_should_reenter_the_selected_host_when_another_checkouts_code_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, running: str, reentered: bool
) -> None:
    # Given: checkout B with the registered gates, and either A's or B's code running in the
    # environment that both checkouts' .venv locators name.
    root = tmp_path / "B"
    repository(root)
    _checkouts(tmp_path, monkeypatch, running)
    calls: list[str] = []

    def reenter(
        registry: Registry, _argv: list[str], *, integrated_verification: bool = False
    ) -> dict[str, Any]:
        calls.append(f"reentered {registry.root.name}, integrated {integrated_verification}")
        return {}

    def run_here(*_args: object, **_kwargs: object) -> dict[str, Any]:
        calls.append("in process")
        return {}

    monkeypatch.setattr(execution, "dispatch_quality_host", reenter)
    monkeypatch.setattr(execution, "native", run_here)
    # When: a native test for checkout B is requested through the front door.
    status = cli.main(
        ["test", "--engine", "rust_educational", "--json", "--repository-root", str(root)]
    )
    # Then: A's code hands the command to B's host; only B's own code runs it in process.
    assert status == 0
    assert calls == (["reentered B, integrated False"] if reentered else ["in process"])


def _unreachable(*_args: object) -> NoReturn:
    pytest.fail("the guard must refuse before reading the environment's inventory")


def test_should_refuse_native_gates_in_process_when_another_checkouts_code_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: A's code running in the shared environment, asked to gate checkout B in process.
    root = _checkouts(tmp_path, monkeypatch, "A")
    monkeypatch.setattr(execution, "_quality_python", lambda _root: Path(__file__))
    monkeypatch.setattr("kamerton_quality.bootstrap._verify_runtime", _unreachable)
    # When: the native gates check that they run in the selected host.
    with pytest.raises(BuildError) as refusal:
        execution._quality_ready(root)
    # Then: the host guard refused, before any inventory check.
    assert "setup-created .venv interpreter" in str(refusal.value)
