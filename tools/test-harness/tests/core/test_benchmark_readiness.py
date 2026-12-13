"""Positive and adjacent-negative readiness warning fixtures; no live host probes."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from kamerton_benchmark.jsonio import require_array, require_object
from kamerton_benchmark.machine.readiness import observe_readiness


def test_should_match_exact_mains_supply_type_when_readiness_is_observed(tmp_path: Path) -> None:
    # Given: online battery-like supplies and one exact offline Mains supply.
    sys_root = tmp_path / "sys"
    proc_root = tmp_path / "proc"
    proc_root.mkdir()
    (proc_root / "loadavg").write_text("0.00 0.00 0.00 1/1 1\n", encoding="utf-8")
    _power_supply(sys_root, "BAT0", "Battery", "1")
    _power_supply(sys_root, "hidpp_battery_0", "Logitech HID++ Device", "1")
    mains = _power_supply(sys_root, "AC", "Mains", "0")
    # When: readiness observes the exact sysfs types.
    offline = observe_readiness(sys_root=sys_root, proc_root=proc_root, logical_cpu_count=1)
    (mains / "online").write_text("1\n", encoding="utf-8")
    online = observe_readiness(sys_root=sys_root, proc_root=proc_root, logical_cpu_count=1)
    # Then: battery-shaped names never masquerade as mains and no fitness claim is made.
    offline_observations = require_object(offline["observations"], "offline observations")
    online_observations = require_object(online["observations"], "online observations")
    offline_mains = require_object(offline_observations["mains"], "offline mains")
    online_mains = require_object(online_observations["mains"], "online mains")
    assert offline_mains["status"] == "offline"
    assert online_mains["status"] == "online"
    assert offline["benchmark_fitness_claim"] == "none"
    assert offline["orchestration_only"] is True
    offline_warnings = [
        require_object(warning, "offline warning")
        for warning in require_array(offline["warnings"], "offline warnings")
    ]
    online_warnings = [
        require_object(warning, "online warning")
        for warning in require_array(online["warnings"], "online warnings")
    ]
    assert any(
        warning["category"] == "mains_power"
        and warning["severity"] == "warning"
        and warning["observed"] == "offline"
        and warning["effect"] == "development_warning_only"
        for warning in offline_warnings
    )
    assert all(warning["category"] != "mains_power" for warning in online_warnings)
    assert offline["development_execution_allowed"] is True
    assert online["development_execution_allowed"] is True


@pytest.mark.parametrize(
    ("relative_path", "observation", "category", "expected_observed"),
    [
        pytest.param("proc/loadavg", "1.500 0 0 1/1 1", "external_load", "1500", id="heavy-load"),
        pytest.param("proc/loadavg", "1.499 0 0 1/1 1", "external_load", None, id="below-load"),
        pytest.param(
            "sys/class/thermal/thermal_zone0/temp", "80000", "temperature", "80000", id="hot"
        ),
        pytest.param(
            "sys/class/thermal/thermal_zone0/temp", "79999", "temperature", None, id="below-hot"
        ),
    ],
)
def test_should_emit_development_warning_when_observation_reaches_recorded_boundary(
    tmp_path: Path,
    relative_path: str,
    observation: str,
    category: str,
    expected_observed: str | None,
) -> None:
    # Given: a host observation at or immediately below its existing recorded warning boundary.
    observed_path = tmp_path / relative_path
    observed_path.parent.mkdir(parents=True)
    observed_path.write_text(observation + "\n", encoding="utf-8")
    # When: readiness observes the isolated host fixture without running an engine.
    readiness = observe_readiness(
        sys_root=tmp_path / "sys", proc_root=tmp_path / "proc", logical_cpu_count=2
    )
    # Then: only the boundary case warns, and neither case becomes a fitness or blocking gate.
    warnings = [
        require_object(warning, "warning")
        for warning in require_array(readiness["warnings"], "warnings")
    ]
    matching = [warning for warning in warnings if warning["category"] == category]
    if expected_observed is None:
        assert matching == []
    else:
        assert len(matching) == 1
        assert matching[0]["severity"] == "warning"
        assert matching[0]["effect"] == "development_warning_only"
        assert matching[0]["observed"] == expected_observed
    assert readiness["benchmark_fitness_claim"] == "none"
    assert readiness["publication_eligible"] is False
    assert readiness["development_execution_allowed"] is True


@pytest.mark.parametrize(
    ("client_name", "expected_observed"),
    [
        pytest.param("firefox", "firefox", id="competing-client"),
        pytest.param("bash", None, id="adjacent-nonclient"),
    ],
)
def test_should_emit_client_warning_when_observed_process_is_a_competing_client(
    tmp_path: Path, client_name: str, expected_observed: str | None
) -> None:
    # Given: one isolated process whose name is inside or outside the existing bounded client set.
    process = tmp_path / "proc" / str(os.getpid() + 1)
    process.mkdir(parents=True)
    (process / "comm").write_text(client_name + "\n", encoding="utf-8")
    # When: readiness observes the fixture rather than the real process namespace.
    readiness = observe_readiness(
        sys_root=tmp_path / "sys", proc_root=tmp_path / "proc", logical_cpu_count=2
    )
    # Then: only the competing client warns, without claiming benchmark fitness or blocking work.
    warnings = [
        require_object(warning, "warning")
        for warning in require_array(readiness["warnings"], "warnings")
    ]
    matching = [warning for warning in warnings if warning["category"] == "competing_clients"]
    if expected_observed is None:
        assert matching == []
    else:
        assert len(matching) == 1
        assert matching[0]["severity"] == "warning"
        assert matching[0]["effect"] == "development_warning_only"
        assert matching[0]["observed"] == expected_observed
    assert readiness["benchmark_fitness_claim"] == "none"
    assert readiness["publication_eligible"] is False
    assert readiness["development_execution_allowed"] is True


def _power_supply(sys_root: Path, name: str, supply_type: str, online: str) -> Path:
    path = sys_root / "class/power_supply" / name
    path.mkdir(parents=True)
    (path / "type").write_text(supply_type + "\n", encoding="utf-8")
    (path / "online").write_text(online + "\n", encoding="utf-8")
    return path
