"""Synthetic sysfs tests for desktop and laptop mains fitness classification."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import cast

import pytest
from benchmark_measurement_support import healthy_boundary, measurement_parameters
from kamerton_benchmark.jsonio import JsonObject, require_array, require_object
from kamerton_benchmark.machine.measurement_fitness import assess_fitness
from kamerton_benchmark.machine.power_policy import observe_mains
from kamerton_benchmark.machine.readiness import observe_readiness
from kamerton_benchmark.supervision.process_supervision import UtilizationSampler

_OVER_SUPPLY_LIMIT = 129


def _write_supply(
    power_supply_dir: Path,
    name: str,
    attributes: Mapping[str, str],
) -> Path:
    entry = power_supply_dir / name
    entry.mkdir(parents=True, exist_ok=True)
    for field_name, content in attributes.items():
        (entry / field_name).write_text(content + "\n", encoding="ascii")
    return entry


def _build_power_supplies(
    sys_root: Path,
    entries: Mapping[str, Mapping[str, str]] | None,
) -> Path:
    power_supply_dir = sys_root / "class/power_supply"
    if entries is None:
        return power_supply_dir
    power_supply_dir.mkdir(parents=True, exist_ok=True)
    for name, attributes in entries.items():
        _write_supply(power_supply_dir, name, attributes)
    return power_supply_dir


def _readiness_mains_and_warning(
    sys_root: Path,
    proc_root: Path,
) -> tuple[JsonObject, JsonObject | None]:
    readiness = observe_readiness(sys_root=sys_root, proc_root=proc_root, logical_cpu_count=2)
    observations = require_object(readiness["observations"], "readiness observations")
    mains = require_object(observations["mains"], "readiness mains")
    warnings = [
        require_object(item, "readiness warning")
        for item in require_array(readiness["warnings"], "readiness warnings")
    ]
    mains_warnings = [item for item in warnings if item["category"] == "mains_power"]
    assert len(mains_warnings) <= 1
    return mains, mains_warnings[0] if mains_warnings else None


def _block_path_open(monkeypatch: pytest.MonkeyPatch, target: Path) -> None:
    original_open = cast(Callable[..., object], Path.open)

    def guarded_open(self: Path, *args: object, **kwargs: object) -> object:
        if self == target:
            raise PermissionError(f"blocked open for {self}")
        return original_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded_open)


def _block_dir_iter(monkeypatch: pytest.MonkeyPatch, target: Path) -> None:
    original_iterdir = Path.iterdir

    def guarded_iterdir(self: Path) -> Iterator[Path]:
        if self == target:
            raise PermissionError(f"blocked iterdir for {self}")
        return original_iterdir(self)

    monkeypatch.setattr(Path, "iterdir", guarded_iterdir)


def _setup_blocked_sensor(
    power_supply_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    attributes: Mapping[str, str],
    blocked_field: str,
) -> None:
    entry = _write_supply(power_supply_dir, name, attributes)
    _block_path_open(monkeypatch, entry / blocked_field)


def _setup_broken_symlink_scope(power_supply_dir: Path, _monkeypatch: pytest.MonkeyPatch) -> None:
    entry = _write_supply(power_supply_dir, "BAT0", {"type": "Battery"})
    (entry / "scope").symlink_to(entry / "missing_scope_target")


def _setup_directory_scope(power_supply_dir: Path, _monkeypatch: pytest.MonkeyPatch) -> None:
    entry = _write_supply(power_supply_dir, "BAT0", {"type": "Battery"})
    (entry / "scope").mkdir()


def _setup_empty_scope(power_supply_dir: Path, _monkeypatch: pytest.MonkeyPatch) -> None:
    entry = _write_supply(power_supply_dir, "BAT0", {"type": "Battery"})
    (entry / "scope").write_text("\n", encoding="ascii")


def _setup_over_supply_limit(power_supply_dir: Path, _monkeypatch: pytest.MonkeyPatch) -> None:
    for index in range(_OVER_SUPPLY_LIMIT):
        _write_supply(
            power_supply_dir,
            f"hidpp_battery_{index:03d}",
            {"type": "Battery", "scope": "Device"},
        )


_UnreadableSetup = Callable[[Path, pytest.MonkeyPatch], None]

_UNREADABLE_SETUPS: dict[str, _UnreadableSetup] = {
    "unreadable-dir": lambda root, monkeypatch: _block_dir_iter(monkeypatch, root),
    "unreadable-type": lambda root, monkeypatch: _setup_blocked_sensor(
        root, monkeypatch, "AC", {"type": "Mains", "online": "1"}, "type"
    ),
    "missing-type": lambda root, _monkeypatch: (root / "UNKNOWN").mkdir(),
    "unreadable-online": lambda root, monkeypatch: _setup_blocked_sensor(
        root, monkeypatch, "AC", {"type": "Mains", "online": "1"}, "online"
    ),
    "unreadable-scope": lambda root, monkeypatch: _setup_blocked_sensor(
        root, monkeypatch, "hidpp_battery_0", {"type": "Battery", "scope": "Device"}, "scope"
    ),
    "broken-symlink-scope": _setup_broken_symlink_scope,
    "directory-scope": _setup_directory_scope,
    "empty-scope": _setup_empty_scope,
    "over-supply-limit": _setup_over_supply_limit,
}


def _setup_unreadable_case(
    sys_root: Path,
    case: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    power_supply_dir = sys_root / "class/power_supply"
    power_supply_dir.mkdir(parents=True, exist_ok=True)
    _UNREADABLE_SETUPS[case](power_supply_dir, monkeypatch)


@pytest.mark.parametrize(
    ("entries", "expected_status", "expected_exact_count", "expected_online_count"),
    [
        pytest.param({}, "online", 0, 0, id="empty-power-supply"),
        pytest.param(
            {"hidpp_battery_0": {"type": "Battery", "scope": "Device"}},
            "online",
            0,
            0,
            id="device-scope-battery-only",
        ),
        pytest.param(
            {"hidpp_battery_0": {"type": "Logitech HID++ Device", "online": "1"}},
            "online",
            0,
            0,
            id="non-battery-peripheral-only",
        ),
        pytest.param(
            {"BAT0": {"type": "Battery"}},
            "unassessable",
            0,
            0,
            id="system-battery-without-scope",
        ),
        pytest.param(
            {"BAT0": {"type": "Battery", "scope": "System"}},
            "unassessable",
            0,
            0,
            id="system-battery-system-scope",
        ),
        pytest.param(
            {"BAT0": {"type": "Battery", "scope": "Unknown"}},
            "unassessable",
            0,
            0,
            id="system-battery-unknown-scope",
        ),
        pytest.param(
            {"AC": {"type": "Mains", "online": "0"}},
            "offline",
            1,
            0,
            id="ac-mains-offline",
        ),
        pytest.param(
            {"AC": {"type": "Mains", "online": "1"}},
            "online",
            1,
            1,
            id="ac-mains-online-1",
        ),
        pytest.param(
            {"AC": {"type": "Mains", "online": "2"}},
            "online",
            1,
            1,
            id="ac-mains-online-2",
        ),
        pytest.param(
            {
                "AC": {"type": "Mains", "online": "1"},
                "BAT0": {"type": "Battery", "scope": "System"},
            },
            "online",
            1,
            1,
            id="ac-online-with-system-battery",
        ),
        pytest.param(
            {
                "AC": {"type": "Mains", "online": "0"},
                "hidpp_battery_0": {"type": "Battery", "scope": "Device"},
            },
            "offline",
            1,
            0,
            id="ac-offline-with-device-battery",
        ),
        pytest.param(
            {
                "AC": {"type": "Mains", "online": "0"},
                "USB_PD": {"type": "USB_PD", "online": "2"},
            },
            "online",
            2,
            1,
            id="usb-pd-online-overrides-offline-ac",
        ),
        pytest.param(None, "unassessable", 0, 0, id="missing-power-supply-dir"),
    ],
)
def test_should_classify_desktop_and_laptop_mains_when_fake_sysfs_varies(
    tmp_path: Path,
    entries: Mapping[str, Mapping[str, str]] | None,
    expected_status: str,
    expected_exact_count: int,
    expected_online_count: int,
) -> None:
    # Given: a synthetic sysfs power_supply tree covering desktop, peripheral, or battery layouts.
    sys_root = tmp_path / "sys"
    proc_root = tmp_path / "proc"
    _build_power_supplies(sys_root, entries)

    # When: both shared mains observation and host readiness read the same synthetic sysfs tree.
    observed = observe_mains(sys_root)
    readiness_mains, warning = _readiness_mains_and_warning(sys_root, proc_root)

    # Then: both observers agree on status, supply counts, closed keys, and readiness warnings.
    assert set(observed) == {"status", "supplies"}
    assert observed["status"] == expected_status
    supplies = require_array(observed["supplies"], "observed supplies")
    assert len(supplies) == expected_exact_count
    assert readiness_mains == {
        "exact_mains_count": expected_exact_count,
        "online_exact_mains_count": expected_online_count,
        "status": expected_status,
    }
    if expected_status == "online":
        assert warning is None
    else:
        assert warning is not None
        expected_severity = "warning" if expected_status == "offline" else "information"
        assert warning["severity"] == expected_severity
        assert warning["observed"] == expected_status


def test_should_report_unassessable_when_power_supply_path_is_a_regular_file(
    tmp_path: Path,
) -> None:
    # Given: a fake sysfs root where class/power_supply is a regular file instead of a directory.
    sys_root = tmp_path / "sys"
    power_supply_path = sys_root / "class/power_supply"
    power_supply_path.parent.mkdir(parents=True)
    power_supply_path.write_text("not a directory\n", encoding="ascii")

    # When: shared mains observation and readiness inspect that malformed power_supply node.
    observed = observe_mains(sys_root)
    readiness_mains, warning = _readiness_mains_and_warning(sys_root, tmp_path / "proc")

    # Then: neither observer treats the malformed non-directory as desktop mains power.
    assert observed == {"status": "unassessable", "supplies": []}
    assert readiness_mains == {
        "exact_mains_count": 0,
        "online_exact_mains_count": 0,
        "status": "unassessable",
    }
    assert warning is not None
    assert warning["severity"] == "information"


@pytest.mark.parametrize(
    "case",
    [
        pytest.param("unreadable-dir", id="unreadable-power-supply-dir"),
        pytest.param("unreadable-type", id="unreadable-type-file"),
        pytest.param("missing-type", id="missing-type-file"),
        pytest.param("unreadable-online", id="unreadable-online-file"),
        pytest.param("unreadable-scope", id="unreadable-battery-scope"),
        pytest.param("broken-symlink-scope", id="broken-symlink-battery-scope"),
        pytest.param("directory-scope", id="directory-battery-scope"),
        pytest.param("empty-scope", id="empty-battery-scope"),
        pytest.param("over-supply-limit", id="over-128-power-supplies"),
    ],
)
def test_should_report_unassessable_when_power_supply_entries_are_unreadable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
) -> None:
    # Given: a fake sysfs power_supply tree with an unreadable, malformed, or oversized entry.
    sys_root = tmp_path / "sys"
    _setup_unreadable_case(sys_root, case, monkeypatch)

    # When: both observe_mains and observe_readiness inspect the synthetic sysfs tree.
    observed = observe_mains(sys_root)
    readiness_mains, warning = _readiness_mains_and_warning(sys_root, tmp_path / "proc")

    # Then: every unreadable or malformed sensor stays unassessable instead of passing as desktop.
    assert observed["status"] == "unassessable"
    assert readiness_mains["status"] == "unassessable"
    assert warning is not None
    assert warning["severity"] == "information"
    assert warning["observed"] == "unassessable"


@pytest.mark.parametrize(
    ("base_entries", "extra_supply", "expected_status"),
    [
        pytest.param(
            {"AC": {"type": "Mains", "online": "1"}},
            ("USB0", {"type": "USB", "online": "1"}, "type"),
            "online",
            id="online-ac-with-unreadable-type",
        ),
        pytest.param(
            {"AC": {"type": "Mains", "online": "1"}},
            ("USB_PD", {"type": "USB_PD"}, None),
            "online",
            id="online-ac-with-usb-pd-missing-online",
        ),
        pytest.param(
            {"AC": {"type": "Mains", "online": "1"}},
            ("hidpp_battery_0", {"type": "Battery", "scope": "Device"}, "scope"),
            "online",
            id="online-ac-with-unreadable-battery-scope",
        ),
        pytest.param(
            {"AC": {"type": "Mains", "online": "0"}},
            ("USB0", {"type": "USB", "online": "0"}, "type"),
            "unassessable",
            id="offline-ac-with-unreadable-type",
        ),
        pytest.param(
            {"AC": {"type": "Mains", "online": "0"}},
            ("BAT0", {"type": "Battery", "scope": "System"}, "scope"),
            "unassessable",
            id="offline-ac-with-unreadable-battery-scope",
        ),
        pytest.param(
            {"hidpp_battery_0": {"type": "Battery", "scope": "Device"}},
            ("USB0", {"type": "USB", "online": "1"}, "type"),
            "unassessable",
            id="device-battery-with-unreadable-type",
        ),
        pytest.param(
            {"hidpp_battery_0": {"type": "Battery", "scope": "Device"}},
            ("hidpp_battery_1", {"type": "Battery", "scope": "Device"}, "scope"),
            "unassessable",
            id="device-battery-with-unreadable-battery-scope",
        ),
    ],
)
def test_should_apply_mixed_supply_precedence_when_valid_and_unreadable_entries_coexist(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    base_entries: Mapping[str, Mapping[str, str]],
    extra_supply: tuple[str, Mapping[str, str], str | None],
    expected_status: str,
) -> None:
    # Given: a readable base power_supply layout paired with an unreadable or incomplete sibling.
    sys_root = tmp_path / "sys"
    power_supply_dir = _build_power_supplies(sys_root, base_entries)
    extra_name, extra_attrs, blocked_field = extra_supply
    extra_entry = _write_supply(power_supply_dir, extra_name, extra_attrs)
    if blocked_field is not None:
        _block_path_open(monkeypatch, extra_entry / blocked_field)

    # When: observe_mains and observe_readiness classify the mixed power_supply directory.
    observed = observe_mains(sys_root)
    readiness_mains, warning = _readiness_mains_and_warning(sys_root, tmp_path / "proc")

    # Then: positive mains beats unreadable siblings; unreadable still blocks offline and desktop.
    assert observed["status"] == expected_status
    assert readiness_mains["status"] == expected_status
    if expected_status == "online":
        assert warning is None
    else:
        assert warning is not None
        assert warning["severity"] == "information"
        assert warning["observed"] == "unassessable"


@pytest.mark.parametrize(
    ("entries", "expected_complaints", "expected_throughout"),
    [
        pytest.param({}, [], True, id="desktop-empty-power-supply"),
        pytest.param(
            {"hidpp_battery_0": {"type": "Battery", "scope": "Device"}},
            [],
            True,
            id="desktop-device-battery-only",
        ),
        pytest.param(
            {"BAT0": {"type": "Battery"}},
            ["mains_unassessable"],
            False,
            id="laptop-system-battery-without-mains",
        ),
        pytest.param(
            {"AC": {"type": "Mains", "online": "0"}},
            ["battery"],
            False,
            id="laptop-offline-mains",
        ),
    ],
)
def test_should_align_fitness_and_supervision_mains_checks_when_host_is_desktop_or_battery(
    tmp_path: Path,
    entries: Mapping[str, Mapping[str, str]],
    expected_complaints: list[str],
    expected_throughout: bool,
) -> None:
    # Given: synthetic sysfs power_supply fixtures plugged into fitness boundaries and supervision.
    sys_root = tmp_path / "sys"
    _build_power_supplies(sys_root, entries)
    observed_mains = observe_mains(sys_root)
    before = healthy_boundary()
    after = healthy_boundary()
    require_object(before["host"], "before host")["mains"] = observed_mains
    require_object(after["host"], "after host")["mains"] = observed_mains
    thresholds = require_object(measurement_parameters(tmp_path / "lock")["fitness"], "fitness")

    # When: fitness assessment and CPU-only process supervision evaluate the same fake sysfs root.
    fitness = assess_fitness(before, after, thresholds)
    diagnostic = UtilizationSampler(
        sys_root=sys_root,
        enabled=True,
        observe_gpu=False,
    ).finish()
    environment = require_object(diagnostic["environment_diagnostics"], "supervision environment")

    # Then: desktop hosts pass mains fitness and supervision; battery/unassessable hosts still fail.
    assert fitness["complaint_codes"] == expected_complaints
    assert fitness["satisfies_explicit_unselected_thresholds"] is expected_throughout
    assert environment["mains_online_throughout"] is expected_throughout
