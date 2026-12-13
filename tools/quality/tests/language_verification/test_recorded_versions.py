"""Version scope reaches real retained producer, input and collector validation."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
from kamerton_quality.coverage_part_data import python_parts, records
from kamerton_quality.development import development_runtime as runtime
from kamerton_quality.development import development_selection as selection
from kamerton_quality.gate_registry import RegistryError
from kamerton_quality.language_verification import state, tool_versions

from tools.quality.tests.development.test_development_selection import (
    _COMPONENTS,
    _IDENTITY,
    _git_inputs,
)
from tools.quality.tests.language_verification.retention_support import produce


@pytest.mark.parametrize(
    "version",
    (pytest.param("new", id="changed-version"), pytest.param("", id="unrecordable-version")),
)
def test_should_retain_genuine_collector_when_only_an_unrelated_tool_version_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, version: str
) -> None:
    # Given: Actual ordinary/SysMonitor executions and hash-bound original producer/parts.
    producer = produce(tmp_path, monkeypatch)
    current = replace(
        producer.runtime,
        tool_versions={
            **producer.runtime.tool_versions,
            "dotnet_educational::dotnet --version": version,
        },
    )
    # When: The real pass validator compares both language and owning-part consumed inputs.
    retained = state.validate_pass(
        producer.root, producer.language.components, producer.language, producer.entry, current
    )
    # Then: The original measured collector survives, without rebinding its old runtime/commit.
    assert retained == (producer.part,)
    assert records.source_proof(retained[0]) == producer.runtime


@pytest.mark.parametrize(
    "change",
    (
        pytest.param("own", id="own-tool-version"),
        pytest.param("missing", id="own-version-unrecordable"),
        pytest.param("removed", id="own-version-missing"),
        pytest.param("packages", id="shared-system-packages"),
        pytest.param("quality-python", id="shared-quality-python"),
        pytest.param("kernel", id="shared-kernel"),
        pytest.param("firmware", id="shared-driver-firmware"),
    ),
)
def test_should_refuse_real_retention_when_a_consumed_recorded_version_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    # Given: A genuine successful tiny producer, not a hand-authored pass label.
    producer = produce(tmp_path, monkeypatch)
    versions = dict(producer.runtime.tool_versions)
    if change in {"own", "missing"}:
        versions["python_fixture::fixture-tool"] = "version-2" if change == "own" else ""
    elif change == "removed":
        del versions["python_fixture::fixture-tool"]
    elif change == "quality-python":
        versions["python"] = "different-distribution-version"
    current = replace(producer.runtime, tool_versions=versions)
    if change == "packages":
        current = replace(current, environment_fingerprint="sha256:" + "2" * 64)
    if change == "kernel":
        current = replace(current, host_kernel="kernel-2")
    if change == "firmware":
        current = replace(current, gpu_driver="firmware-2")
    # When: Retention uses the real selector and complete consumed-input projection.
    kept, refused = state.select_passes(
        producer.root,
        (producer.language,),
        {"language_passes": {"python": producer.entry}},
        current,
    )
    # Then: Even an unchanged source commit cannot borrow measured coverage across this change.
    assert kept == {}
    assert refused["python"] == (
        "language recorded runtime versions are unavailable: "
        if change == "missing"
        else "language source or runtime inputs changed since its genuine producer"
    )


@pytest.mark.parametrize(
    "missing",
    (pytest.param(False, id="changed-version"), pytest.param(True, id="unrecordable-version")),
)
def test_should_select_every_real_tool_consumer_when_a_multi_language_version_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, missing: bool
) -> None:
    # Given: One host is used by .NET and Julia; quality tooling does not consume that host.
    _git_inputs(monkeypatch, {})
    owners = frozenset({"dotnet_educational", "julia"})
    before = replace(
        _IDENTITY,
        tool_versions={
            **_IDENTITY.tool_versions,
            **dict.fromkeys(tool_versions.version_keys("shared-native-tool", owners), "version-1"),
        },
    )
    current = replace(
        before,
        tool_versions={
            **before.tool_versions,
            **dict.fromkeys(
                tool_versions.version_keys("shared-native-tool", owners),
                "" if missing else "version-2",
            ),
        },
    )
    # When: The same per-consumer runtime projection drives ordinary and instrumented selection.
    selected = selection.select_components(
        tmp_path,
        _COMPONENTS,
        dict.fromkeys((row.component_id for row in _COMPONENTS), "a" * 40),
        (before, current),
        instrumented=True,
    )
    # Then: Both actual consumers run; the unrelated tooling pass stays reusable.
    assert selected.run == owners
    assert selected.kept == {"quality_tools": "a" * 40}
    assert runtime.runtime_projection(
        before, frozenset({"quality_tools"})
    ) == runtime.runtime_projection(current, frozenset({"quality_tools"}))
    if missing:
        with pytest.raises(RegistryError, match="consumed runtime versions are unavailable"):
            runtime.runtime_projection(current, owners)


def test_should_allow_combination_when_only_unconsumed_engine_versions_differ(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: A genuine measured collector and a second proof with the same shared versions.
    producer = produce(tmp_path, monkeypatch)
    other = replace(producer.part, part_id="tooling")
    current = replace(
        producer.runtime,
        tool_versions={
            **producer.runtime.tool_versions,
            "cpp_kokkos::Kokkos": "new-version",
        },
    )
    monkeypatch.setattr(
        records,
        "source_proof",
        lambda part: producer.runtime if part.part_id == "python" else current,
    )
    # When: Composition compares shared context; each part's own tools are separately input-bound.
    python_parts.require_matching_context((producer.part, other))
    # Then: An unrelated SDK version is not an invented global runtime dependency.
    assert runtime.shared_runtime(producer.runtime) == runtime.shared_runtime(current)
