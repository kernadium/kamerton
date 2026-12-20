"""Route-scoped frontdoor tool version validation and Mojo CPU vs mixed doctor checks."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pytest
from kamerton_build import doctor
from kamerton_build.registry import BuildError, Registry
from kamerton_build.version_predicates import match_probe_output

from tools.quality.tests.build_frontdoor.build_frontdoor_support import ROOT, repository
from tools.quality.tests.native_toolchains.test_doctor_environment import _matching_probes

_USAGE = 2


@dataclass(frozen=True, slots=True)
class _MojoCcCase:
    route: str | None
    cc_banner: str
    expected_ready: bool
    expected_observed: str


@pytest.mark.parametrize(
    ("predicate", "stdout", "expected_match", "expected_label"),
    (
        pytest.param(
            ">=13.3,<=16.2.1",
            "cc (Ubuntu 13.3.0-6ubuntu2~24.04) 13.3.0\nCopyright (C) 2023",
            True,
            "13.3.0",
            id="ubuntu-gcc-13-3-in-cpu-range",
        ),
        pytest.param(
            ">=13.3,<=16.2.1",
            "cc (Ubuntu 13.3.0-6ubuntu2~24.04.2) 13.3.0\nCopyright (C) 2023",
            True,
            "13.3.0",
            id="ubuntu-2404-point-release-gcc-13-3-in-cpu-range",
        ),
        pytest.param(
            ">=13.3,<=16.2.1",
            "x86_64-linux-gnu-gcc-13 (Ubuntu 13.3.0-6ubuntu2~24.04.2) 13.3.0",
            True,
            "13.3.0",
            id="target-prefixed-gcc-13-in-cpu-range",
        ),
        pytest.param(
            ">=13.3,<=16.2.1",
            "cc (GCC) 16.2.1 20261029 (Red Hat 16.2.1-3)\nCopyright (C) 2026",
            True,
            "16.2.1",
            id="fedora-gcc-16-2-1-in-cpu-range",
        ),
        pytest.param(
            ">=13.3,<=16.2.1",
            "cc (Ubuntu 13.2.0-23ubuntu4) 13.2.0\nCopyright (C) 2022",
            False,
            "13.2.0",
            id="ubuntu-gcc-13-2-below-cpu-range",
        ),
        pytest.param(
            ">=13.3,<=16.2.1",
            "cc (GCC) 16.2.2 20261201 (Red Hat 16.2.2-1)\nCopyright (C) 2026",
            False,
            "16.2.2",
            id="fedora-gcc-16-2-2-above-cpu-range",
        ),
        pytest.param(
            ">=13.3,<=16.2.1",
            "cc (GCC) 16.3.0 20270101 (Red Hat 16.3.0-1)\nCopyright (C) 2027",
            False,
            "16.3.0",
            id="fedora-gcc-16-3-above-cpu-range",
        ),
        pytest.param(
            ">=13.3,<=16.2.1",
            "cc (Ubuntu 13.3.0-6ubuntu2~24.04) 13.3.0-custom",
            False,
            "13.3.0-custom",
            id="ubuntu-gcc-suffixed-version-refused",
        ),
        pytest.param(
            ">=13.3,<=16.2.1",
            "cc (Ubuntu 13.3.0-6ubuntu2~24.04) 13.3.0~rc1",
            False,
            "13.3.0~rc1",
            id="ubuntu-gcc-tilde-prerelease-refused",
        ),
        pytest.param(
            ">=13.3,<=16.2.1",
            "cc (Ubuntu 13.3.0-6ubuntu2~24.04) 13.3.0~rc1 16.2.1",
            False,
            "13.3.0~rc1",
            id="ubuntu-gcc-invalid-token-does-not-fall-through",
        ),
        pytest.param(
            "==16.2.1",
            "cc (Ubuntu 13.3.0-6ubuntu2~24.04) 16.2.1~custom",
            False,
            "16.2.1~custom",
            id="ubuntu-gcc-tilde-custom-refused-by-exact",
        ),
        pytest.param(
            "==16.2.1",
            "cc (Ubuntu 13.3.0-6ubuntu2~24.04) 1!16.2.1",
            False,
            "1!16.2.1",
            id="ubuntu-gcc-epoch-refused-by-exact",
        ),
        pytest.param(
            ">=13.3,<=16.2.1",
            "cc (Ubuntu 13.3.0-6ubuntu2~24.04) 1!16.2.1",
            False,
            "1!16.2.1",
            id="ubuntu-gcc-epoch-refused-by-cpu-range",
        ),
        pytest.param(
            ">=13.3,<=16.2.1",
            "cc (Ubuntu 16.2.1-1) garbage\n16.2.1",
            False,
            "garbage",
            id="ubuntu-gcc-garbage-field-does-not-fall-through-to-line2",
        ),
        pytest.param(
            "==16.2.1",
            "cc (Ubuntu 16.2.1-1) garbage\n16.2.1",
            False,
            "garbage",
            id="ubuntu-gcc-garbage-field-refused-by-exact",
        ),
        pytest.param(
            ">=13.3,<=16.2.1",
            "cc (Ubuntu 13.3.0-6ubuntu2~24.04) bogus 16.2.1",
            False,
            "bogus",
            id="ubuntu-gcc-bogus-prefix-does-not-fall-through",
        ),
        pytest.param(
            "==16.2.1",
            "cc (Ubuntu 13.3.0-6ubuntu2~24.04) 16.2.1(bad)",
            False,
            "16.2.1(bad)",
            id="ubuntu-gcc-trailing-paren-suffix-refused",
        ),
        pytest.param(
            ">=13.3,<=16.2.1",
            "cc (Ubuntu 13.3.0-6ubuntu2~24.04)\n16.2.1",
            False,
            "cc (Ubuntu 13.3.0-6ubuntu2~24.04)",
            id="ubuntu-gcc-missing-trailing-version-does-not-fall-through",
        ),
        pytest.param(
            ">=13.3,<=16.2.1",
            "cc (Ubuntu 13.3.0-6ubuntu2~24.04)",
            False,
            "cc (Ubuntu 13.3.0-6ubuntu2~24.04)",
            id="ubuntu-gcc-missing-trailing-version-refused",
        ),
        pytest.param(
            "==16.2.1",
            "cc (Ubuntu 13.3.0-6ubuntu2~24.04) 13.3.0",
            False,
            "13.3.0",
            id="ubuntu-gcc-13-3-refused-by-exact-mixed-pin",
        ),
    ),
)
def test_should_extract_full_post_tag_version_field_from_cc_banners_when_probing(
    predicate: str, stdout: str, expected_match: bool, expected_label: str
) -> None:
    # Given: a tagged host cc banner carrying vendor or distro metadata before the version field.
    # When: matching the banner against a CPU-route range or exact mixed predicate.
    matched, label = match_probe_output(predicate, stdout)
    # Then: only a complete PEP 440 post-tag field matches and invalid fields never fall through.
    assert matched is expected_match
    assert label == expected_label


@pytest.mark.parametrize(
    ("family", "field_name", "mutation_kind"),
    (
        pytest.param("mojo", "route_tool_versions", "invalid-route", id="mixed-route-disallowed"),
        pytest.param("mojo", "route_tool_versions", "undeclared-tool", id="undeclared-route-tool"),
        pytest.param("mojo", "route_tool_versions", "opaque-range", id="opaque-route-range"),
        pytest.param("mojo", "route_tool_version_reasons", "missing-reason", id="missing-reason"),
        pytest.param("mojo", "route_tool_version_reasons", "extra-reason", id="orphan-reason"),
        pytest.param("cpp", "route_tool_versions", "unoffered-route", id="gpu-only-cpu-route"),
    ),
)
def test_should_refuse_invalid_route_tool_versions_when_registry_loads(
    tmp_path: Path, family: str, field_name: str, mutation_kind: str
) -> None:
    # Given: a copy of spec/quality-gates.json with a planted route_tool_versions defect.
    repository(tmp_path)
    gates_path = tmp_path / "spec/quality-gates.json"
    document = json.loads(gates_path.read_text(encoding="utf-8"))
    target = document["frontdoor"]["families"][family]
    if mutation_kind == "invalid-route":
        target["route_tool_versions"]["mixed"] = {"cc": ">=13.3,<=16.2.1"}
        target["route_tool_version_reasons"]["mixed"] = {"cc": "not allowed on mixed"}
    elif mutation_kind == "undeclared-tool":
        target["route_tool_versions"]["cpu"]["not-a-tool"] = ">=1.0"
        target["route_tool_version_reasons"]["cpu"]["not-a-tool"] = "undeclared"
    elif mutation_kind == "opaque-range":
        target["route_tool_versions"]["cpu"]["cc"] = ">=13.3git"
    elif mutation_kind == "missing-reason":
        del target["route_tool_version_reasons"]["cpu"]["cc"]
    elif mutation_kind == "extra-reason":
        target["route_tool_version_reasons"]["cpu"]["make"] = "unmatched reason"
    else:
        target["route_tool_versions"] = {"cpu": {"ninja": ">=1.11"}}
        target["route_tool_version_reasons"] = {"cpu": {"ninja": "unoffered route"}}
    gates_path.write_text(json.dumps(document), encoding="utf-8")
    # When: Registry.load validates frontdoor families and component route scopes.
    # Then: every invalid route-scoped tool override fails closed with exit 2.
    with pytest.raises(BuildError, match=f"field {field_name}") as caught:
        Registry.load(tmp_path)
    assert caught.value.code == _USAGE


def test_should_load_live_route_tool_versions_matching_quality_gates_when_registry_loads() -> None:
    # Given: live spec/quality-gates.json read independently alongside Registry.load.
    raw_mojo = json.loads((ROOT / "spec/quality-gates.json").read_bytes())["frontdoor"]["families"][
        "mojo"
    ]
    # When: the frontdoor registry loads the live configuration.
    mojo = Registry.load(ROOT).configuration["families"]["mojo"]
    # Then: default and CPU-route cc predicates and reasons match JSON and remain distinct.
    assert mojo["tool_versions"]["cc"] == raw_mojo["tool_versions"]["cc"]
    assert mojo["tool_version_reasons"]["cc"] == raw_mojo["tool_version_reasons"]["cc"]
    assert mojo["route_tool_versions"]["cpu"]["cc"] == raw_mojo["route_tool_versions"]["cpu"]["cc"]
    assert (
        mojo["route_tool_version_reasons"]["cpu"]["cc"]
        == raw_mojo["route_tool_version_reasons"]["cpu"]["cc"]
    )
    assert mojo["route_tool_versions"]["cpu"]["cc"] != mojo["tool_versions"]["cc"]
    assert mojo["route_tool_version_reasons"]["cpu"]["cc"].strip()


@pytest.mark.parametrize(
    "case",
    (
        pytest.param(
            _MojoCcCase(
                route="cpu",
                cc_banner="cc (Ubuntu 13.3.0-6ubuntu2~24.04.2) 13.3.0",
                expected_ready=True,
                expected_observed="13.3.0",
            ),
            id="cpu-accepts-ubuntu-13-3",
        ),
        pytest.param(
            _MojoCcCase(
                route="cpu",
                cc_banner="cc (GCC) 16.2.1 20261029 (Red Hat 16.2.1-3)",
                expected_ready=True,
                expected_observed="16.2.1",
            ),
            id="cpu-accepts-fedora-16-2-1",
        ),
        pytest.param(
            _MojoCcCase(
                route="cpu",
                cc_banner="cc (Ubuntu 13.2.0-23ubuntu4) 13.2.0",
                expected_ready=False,
                expected_observed="13.2.0",
            ),
            id="cpu-refuses-13-2",
        ),
        pytest.param(
            _MojoCcCase(
                route="cpu",
                cc_banner="cc (GCC) 16.2.2 20261201 (Red Hat 16.2.2-1)",
                expected_ready=False,
                expected_observed="16.2.2",
            ),
            id="cpu-refuses-16-2-2",
        ),
        pytest.param(
            _MojoCcCase(
                route="cpu",
                cc_banner="cc (GCC) 16.3.0 20270101 (Red Hat 16.3.0-1)",
                expected_ready=False,
                expected_observed="16.3.0",
            ),
            id="cpu-refuses-16-3",
        ),
        pytest.param(
            _MojoCcCase(
                route="cpu",
                cc_banner="cc (Ubuntu 13.3.0-6ubuntu2~24.04) 13.3.0~rc1",
                expected_ready=False,
                expected_observed="13.3.0~rc1",
            ),
            id="cpu-refuses-tilde-rc",
        ),
        pytest.param(
            _MojoCcCase(
                route=None,
                cc_banner="cc (Ubuntu 13.3.0-6ubuntu2~24.04.2) 13.3.0",
                expected_ready=False,
                expected_observed="13.3.0",
            ),
            id="default-mixed-refuses-ubuntu-13-3",
        ),
        pytest.param(
            _MojoCcCase(
                route="mixed",
                cc_banner="cc (Ubuntu 13.3.0-6ubuntu2~24.04.2) 13.3.0",
                expected_ready=False,
                expected_observed="13.3.0",
            ),
            id="explicit-mixed-refuses-ubuntu-13-3",
        ),
        pytest.param(
            _MojoCcCase(
                route=None,
                cc_banner="cc (Ubuntu 13.3.0-6ubuntu2~24.04) 16.2.1~custom",
                expected_ready=False,
                expected_observed="16.2.1~custom",
            ),
            id="default-mixed-refuses-tilde-custom",
        ),
        pytest.param(
            _MojoCcCase(
                route=None,
                cc_banner="cc (Ubuntu 13.3.0-6ubuntu2~24.04) 1!16.2.1",
                expected_ready=False,
                expected_observed="1!16.2.1",
            ),
            id="default-mixed-refuses-epoch",
        ),
        pytest.param(
            _MojoCcCase(
                route=None,
                cc_banner="cc (Ubuntu 16.2.1-1) garbage\n16.2.1",
                expected_ready=False,
                expected_observed="garbage",
            ),
            id="default-mixed-refuses-garbage-before-line2",
        ),
        pytest.param(
            _MojoCcCase(
                route=None,
                cc_banner="cc (GCC) 16.2.1 20261029 (Red Hat 16.2.1-3)",
                expected_ready=True,
                expected_observed="16.2.1",
            ),
            id="default-mixed-accepts-16-2-1",
        ),
        pytest.param(
            _MojoCcCase(
                route="mixed",
                cc_banner="cc (GCC) 16.2.1 20261029 (Red Hat 16.2.1-3)",
                expected_ready=True,
                expected_observed="16.2.1",
            ),
            id="explicit-mixed-accepts-16-2-1",
        ),
    ),
)
def test_should_apply_bounded_cpu_cc_range_only_on_cpu_route_when_doctor_inspects_mojo(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: _MojoCcCase,
) -> None:
    # Given: matching Mojo prerequisites and one observed host cc banner under CPU or mixed route.
    registry = repository(tmp_path)
    raw_mojo = json.loads((tmp_path / "spec/quality-gates.json").read_bytes())["frontdoor"][
        "families"
    ]["mojo"]
    expected_required = (
        raw_mojo["route_tool_versions"]["cpu"]["cc"]
        if case.route == "cpu"
        else raw_mojo["tool_versions"]["cc"]
    )
    expected_reason = (
        raw_mojo["route_tool_version_reasons"]["cpu"]["cc"]
        if case.route == "cpu"
        else raw_mojo["tool_version_reasons"]["cc"]
    )
    _matching_probes(registry, monkeypatch)
    base_probe = doctor._probe

    def probe(argv: list[str], root: str) -> tuple[bool, str]:
        if argv == ["cc", "--version"]:
            return True, case.cc_banner
        return base_probe(argv, root)

    monkeypatch.setattr(doctor, "_probe", probe)
    monkeypatch.setattr("kamerton_build.doctor.shutil.which", lambda _name: "/fixture/tool")
    # When: doctor inspects Mojo with the selected route.
    report = doctor.inspect(registry, registry.select(None, "mojo"), route=case.route)
    mojo = next(row for row in report["toolchains"] if row["family"] == "mojo")
    cc_info = mojo["tool_versions"]["cc"]
    # Then: CPU route enforces the JSON CPU range while mixed/default enforces the exact JSON pin.
    assert cc_info["required"] == expected_required
    assert cc_info["reason"] == expected_reason
    assert cc_info["observed"] == case.cc_banner
    assert cc_info["observed_version"] == case.expected_observed
    assert cc_info["matching"] is case.expected_ready
    assert (mojo["status"] == "ready") is case.expected_ready
