"""Configured native build projection and original-Git report authentication."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import cast

import pytest
from kamerton_benchmark.hardware_limits.errors import ConfigurationError
from kamerton_benchmark.hardware_limits.probe_reports.cpu_roof_probe_report import (
    load_verified_cpu_roof_probe_report,
)
from kamerton_benchmark.hardware_limits.probe_reports.native_source import verified_probe_source
from kamerton_benchmark.hardware_limits.probe_reports.roof_probe_report import (
    load_verified_roof_probe_report,
)
from kamerton_benchmark.hardware_limits.schemas import JsonObject
from kamerton_smoke.native_probe_inputs import configured_probe_source
from kamerton_smoke.source_inputs import SourceInputError

from hardware_limits.hardware_limits_cpu_support import create_cpu_roof_probe_fixture
from hardware_limits.hardware_limits_rocm_support import create_roof_probe_fixture
from hardware_limits.hardware_limits_source_support import create_probe_source


@pytest.mark.parametrize("target", [pytest.param("cpu", id="cpu"), pytest.param("rocm", id="rocm")])
def test_should_read_only_current_report_shape_when_native_source_fields_are_required(
    tmp_path: Path, target: str
) -> None:
    # Given: a synthetic report whose current source projection has actual Git objects.
    fixture = (
        create_cpu_roof_probe_fixture(tmp_path)
        if target == "cpu"
        else create_roof_probe_fixture(tmp_path)
    )
    verify = (
        load_verified_cpu_roof_probe_report if target == "cpu" else load_verified_roof_probe_report
    )
    # When: the ordinary current report reader authenticates the complete new shape.
    verified = verify(fixture.write(), repository_root=fixture.repository_root)
    # Then: the same report without its source object is refused, never upgraded.
    assert verified.artifact.document == fixture.document
    del cast(JsonObject, fixture.document["execution_binding"])["source"]
    with pytest.raises(ConfigurationError, match="source"):
        verify(fixture.write(), repository_root=fixture.repository_root)


@pytest.mark.parametrize("target", [pytest.param("cpu", id="cpu"), pytest.param("rocm", id="rocm")])
def test_should_replay_original_build_when_checkout_and_ignored_neighbors_change(
    tmp_path: Path, target: str
) -> None:
    # Given: real isolated Git objects for one explicit synthetic build profile.
    source = create_probe_source(tmp_path, target)
    (tmp_path / "src/fixture-native.cpp").write_text("// later checkout\n", encoding="ascii")
    (tmp_path / ".git/info/exclude").write_text("ignored-neighbor.cpp\n", encoding="ascii")
    (tmp_path / "ignored-neighbor.cpp").write_text("// not consumed\n", encoding="ascii")
    # When: report admission replays the recorded projection, not today's checkout.
    actual = verified_probe_source(tmp_path, source, target)
    # Then: the original exact tree and nullable public commit remain unchanged.
    assert actual == source
    assert actual["source_commit"] is None


@pytest.mark.parametrize(
    "field",
    [
        pytest.param("source_commit", id="source_commit"),
        pytest.param("source_tree", id="source_tree"),
        pytest.param("source_object_format", id="source_object_format"),
        pytest.param("source_input_paths", id="source_input_paths"),
        pytest.param("spec_versions", id="spec_versions"),
        pytest.param("file_format_versions", id="file_format_versions"),
        pytest.param("protocol_versions", id="protocol_versions"),
    ],
)
def test_should_refuse_old_or_partial_source_when_one_closed_field_is_missing(
    tmp_path: Path, field: str
) -> None:
    # Given: an authenticated source object with exactly one planted missing member.
    source = create_probe_source(tmp_path, "cpu")
    del source[field]
    # When: the current reader inspects the report's embedded source.
    with pytest.raises(ConfigurationError, match="seven closed fields"):
        verified_probe_source(tmp_path, source, "cpu")
    # Then: no old shape or partial metadata is inferred from today's checkout.
    assert field not in source


@pytest.mark.parametrize(
    "defect",
    [
        pytest.param("used-version", id="used-version"),
        pytest.param("unknown-key", id="unknown-key"),
        pytest.param("object-format", id="object-format"),
        pytest.param("public-commit", id="public-commit"),
        pytest.param("path-omission", id="path-omission"),
        pytest.param("path-addition", id="path-addition"),
        pytest.param("wrong-target", id="wrong-target"),
    ],
)
def test_should_refuse_rebound_source_when_a_report_projection_is_changed(
    tmp_path: Path, defect: str
) -> None:
    # Given: genuine fixture Git objects and an independently planted source defect.
    source = deepcopy(create_probe_source(tmp_path, "cpu"))
    target = "cpu"
    if defect == "used-version":
        cast(JsonObject, source["spec_versions"])["diagnostic_policy"] = "diagnostic_cpu_roofs_v99"
    elif defect == "unknown-key":
        cast(JsonObject, source["protocol_versions"])["unknown_meaning"] = "unknown_v1"
    elif defect == "object-format":
        source["source_object_format"] = "sha256"
    elif defect == "public-commit":
        source["source_commit"] = "a" * 40
    elif defect == "path-omission":
        cast(list[str], source["source_input_paths"]).pop()
    elif defect == "path-addition":
        cast(list[str], source["source_input_paths"]).append("z-extra.cpp")
    else:
        target = "rocm"
    # When: ordinary admission authenticates the original source-owned projection.
    with pytest.raises(ConfigurationError, match="native probe build source binding refused"):
        verified_probe_source(tmp_path, source, target)
    # Then: no self-asserted list, foreign target or invented version is accepted.
    assert source["source_tree"]


def test_should_leave_development_unbound_when_a_consumed_input_is_dirty(tmp_path: Path) -> None:
    # Given: committed configured inputs, then a changed actual source file.
    create_probe_source(tmp_path, "cpu")
    (tmp_path / "src/fixture-native.cpp").write_text("// dirty\n", encoding="ascii")
    # When: the build producer captures this configured source list.
    source, committed = configured_probe_source(
        tmp_path, "cpu-tests-off", ("src/fixture-native.cpp",)
    )
    # Then: this image cannot publish authenticated source metadata.
    assert (source, committed) == ({}, False)


def test_should_refuse_configured_addition_when_compiled_sources_differ(tmp_path: Path) -> None:
    # Given: a committed source-owned roster for exactly one translation unit.
    create_probe_source(tmp_path, "cpu")
    # When: actual CMake targets include an extra neighboring translation unit.
    with pytest.raises(SourceInputError, match="configured target sources differ"):
        configured_probe_source(
            tmp_path, "cpu-tests-off", ("src/extra.cpp", "src/fixture-native.cpp")
        )
    # Then: the declaration cannot silently become a conservative family union.
    assert not (tmp_path / "src/extra.cpp").exists()
