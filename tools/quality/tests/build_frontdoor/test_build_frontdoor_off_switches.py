"""Every telemetry and background-network off-switch is named in every place that carries it."""

from __future__ import annotations

import json
import re
from collections.abc import Collection, Mapping
from pathlib import Path

from kamerton_build import process_environment
from kamerton_build.adapters import dotnet

from tools.quality.tests.build_frontdoor.build_frontdoor_support import ROOT

# DOTNET_NOLOGO is not in this class: it only hides the welcome text and sends nothing, so the
# closed coverage environment carries it and no other place needs to.
_OFF_SWITCH = re.compile(r"TELEMETRY|OPTOUT|NOTIFY_DISABLE|VULNERABILITY_CHECK_DISABLE")
_DOTNET_FAMILY_NAME = re.compile(r"^(DOTNET|ORT)_")


def _off_switch_names(names: Collection[str]) -> set[str]:
    return {name for name in names if _OFF_SWITCH.search(name)}


def _missing_where(
    places: Mapping[str, Collection[str]], required: Collection[str]
) -> dict[str, list[str]]:
    """For each place, the required off-switch names it does not name."""
    return {
        place: sorted(set(required) - set(names))
        for place, names in places.items()
        if set(required) - set(names)
    }


def _closed_environment_names(root: Path) -> set[str]:
    execution = json.loads((root / "spec/decisions/COV-001.json").read_bytes())["execution"]
    return set(execution["environment"]["allowlist"]["exact_values"])


def _native_child_names(root: Path) -> set[str]:
    return {*process_environment.CALLER_VARIABLES, *process_environment.environment({}, root=root)}


def test_should_name_the_place_that_lacks_an_off_switch_when_one_place_is_missing_it() -> None:
    # Given: two places that carry the same two off-switches, one of them without the second
    places = {
        "closed environment": {"A_TELEMETRY_OPTOUT", "B_NOTIFY_DISABLE", "PATH"},
        "native child": {"A_TELEMETRY_OPTOUT", "PATH"},
    }
    # When: the places are compared with the off-switches named anywhere
    missing = _missing_where(places, _off_switch_names(set().union(*places.values())))
    # Then: only the place without the second off-switch is reported, with that name
    assert missing == {"native child": ["B_NOTIFY_DISABLE"]}


def test_should_carry_every_off_switch_named_anywhere_when_the_places_are_compared(
    tmp_path: Path,
) -> None:
    # Given: the closed coverage environment, the native child environment and the .NET
    # adapter, each as the repository states it
    closed = _closed_environment_names(ROOT)
    child = _native_child_names(tmp_path)
    dotnet_text = json.loads((ROOT / "spec/quality-gates.json").read_bytes())["frontdoor"][
        "families"
    ]["dotnet"]["telemetry"]
    named = _off_switch_names(closed | child)
    dotnet_named = {name for name in named if _DOTNET_FAMILY_NAME.match(name)}
    reported_by_adapter = {
        name for name in dotnet_named if "probe" in dotnet.telemetry({name: "probe"}).values()
    }
    # When: each off-switch is looked up in every place that should name it
    missing = _missing_where(
        {
            "COV-001 exact values": closed,
            "native child environment": child,
        },
        named,
    )
    missing.update(
        _missing_where(
            {
                "doctor's .NET report": reported_by_adapter,
                "the .NET family's telemetry text": {
                    name for name in dotnet_named if name in dotnet_text
                },
            },
            dotnet_named,
        )
    )
    # Then: no place lacks an off-switch that another place names
    assert missing == {}
