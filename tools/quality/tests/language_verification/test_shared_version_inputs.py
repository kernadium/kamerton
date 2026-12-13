"""Every shared stack is recorded; retained collector inputs keep their own versions too."""

from __future__ import annotations

import json
from dataclasses import replace
from importlib import metadata
from pathlib import Path

import pytest
from kamerton_quality.coverage_evidence import coverage_part_replay
from kamerton_quality.development import development_runtime as runtime
from kamerton_quality.gate_registry import RegistryError
from kamerton_quality.language_verification import release, session, tool_versions

from tools.quality.tests.development.test_development_selection import _IDENTITY
from tools.quality.tests.language_verification.retention_support import produce
from tools.quality.tests.language_verification.version_observation_support import (
    install_shared_observations,
)

_ROCM = ("rocm", "rocm-sdk-core", "rocm-sdk-devel", "rocm-sdk-libraries", "rocm-sdk-device-gfx1151")


@pytest.mark.parametrize(
    ("action", "package"),
    (
        pytest.param("add", "rocm-sdk-device-gfx1201", id="add-device"),
        pytest.param("change", "rocm-sdk-device-gfx1201", id="change-device"),
        pytest.param("remove", "rocm-sdk-device-gfx1201", id="remove-device"),
        pytest.param("add", "rocm-sdk-libraries-extra", id="add-library"),
        pytest.param("change", "rocm-sdk-libraries-extra", id="change-library"),
        pytest.param("remove", "rocm-sdk-libraries-extra", id="remove-library"),
    ),
)
def test_should_invalidate_shared_context_when_an_additional_installed_rocm_distribution_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, action: str, package: str
) -> None:
    # Given: The core stack plus an extra device/library, with no gfx1151 requirement.
    rocm_observer = runtime._rocm_version
    install_shared_observations(monkeypatch)
    versions = dict.fromkeys(_ROCM[:-1], "observed-core")
    if action != "add":
        versions[package] = "observed-extra-1"
    monkeypatch.setattr(runtime, "_rocm_version", rocm_observer)
    monkeypatch.setattr(
        runtime,
        "_python_inventory",
        lambda *_args: {"distributions": list(map(list, versions.items()))},
    )
    before = runtime.observe_runtime(tmp_path, ())
    if action == "remove":
        del versions[package]
    else:
        versions[package] = "observed-extra-2"
    # When: The production observer records the installed relevant ROCm package census.
    after = runtime.observe_runtime(tmp_path, ())
    # Then: All consumers invalidate even though core/LLVM versions and source remain unchanged.
    assert before is not None and after is not None
    assert before.complete() and after.complete()
    assert runtime.changed_version_consumers(before, after, frozenset({"mojo", "python_jax"})) == (
        frozenset({"mojo", "python_jax"}),
        True,
    )


@pytest.mark.parametrize(
    "extra",
    (
        pytest.param(("ROCM.SDK.CORE", "conflicting"), id="normalized-version-conflict"),
        pytest.param(("rocm-sdk-device-gfx1201", ""), id="empty-extra-version"),
    ),
)
def test_should_refuse_stack_census_when_an_installed_rocm_distribution_is_ambiguous_or_empty(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    extra: tuple[str, str],
) -> None:
    # Given: Core-stack completeness alone cannot bless duplicate names or an empty extra version.
    inventory = {"distributions": [[name, "observed"] for name in _ROCM] + [list(extra)]}
    # When: The actual normalized relevant-distribution census is validated.
    with pytest.raises(RegistryError, match="shared ROCm distribution versions are unavailable"):
        tool_versions.rocm_versions(inventory)
    # Then: No malformed installed entry is silently filtered out of the shared stack record.
    monkeypatch.setattr(runtime, "_python_inventory", lambda *_args: inventory)
    assert runtime._rocm_version(tmp_path) == ""


def test_should_record_one_version_when_lib_and_lib64_expose_the_same_rocm_distributions(
    tmp_path: Path,
) -> None:
    # Given: A real metadata search through lib and its lib64 symlink, like the installed venv.
    packages = tmp_path / "lib/python3.14/site-packages"
    packages.mkdir(parents=True)
    (tmp_path / "lib64").symlink_to("lib", target_is_directory=True)
    for name in _ROCM:
        directory = packages / (name.replace("-", "_") + "-10.1.0.dist-info")
        directory.mkdir()
        (directory / "METADATA").write_text(f"Name: {name}\nVersion: 10.1.0\n")
    distributions = [
        [str(row.metadata["Name"]), str(row.version)]
        for row in metadata.distributions(
            path=[str(packages), str(tmp_path / "lib64/python3.14/site-packages")]
        )
    ]
    distributions.append(["ROCM.SDK.CORE", "10.1.0"])
    # When: Identical normalized name/version pairs from both paths reach the real census.
    observed = json.loads(tool_versions.rocm_versions({"distributions": distributions}))
    # Then: The complete shared stack is recordable without inventing or losing versions.
    assert len(distributions) == 2 * len(_ROCM) + 1
    assert observed == dict.fromkeys(_ROCM, "10.1.0")


@pytest.mark.parametrize(
    "package",
    (
        pytest.param("rocm", id="rocm"),
        pytest.param("rocm-sdk-core", id="rocm-sdk-core"),
        pytest.param("rocm-sdk-devel", id="rocm-sdk-devel"),
        pytest.param("rocm-sdk-libraries", id="rocm-sdk-libraries"),
        pytest.param("rocm-sdk-device-gfx1151", id="rocm-sdk-device-gfx1151"),
    ),
)
def test_should_select_all_consumers_when_a_non_rpm_rocm_distribution_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, package: str
) -> None:
    # Given: Installed GPU libraries come from pip; LLVM/RPM/kernel strings remain unchanged.
    rocm_observer = runtime._rocm_version
    install_shared_observations(monkeypatch)
    versions = dict.fromkeys(_ROCM, "observed-version-1")
    monkeypatch.setattr(runtime, "_rocm_version", rocm_observer)
    monkeypatch.setattr(
        runtime,
        "_python_inventory",
        lambda *_args: {"distributions": list(map(list, versions.items()))},
    )
    before = runtime.observe_runtime(tmp_path, ())
    versions[package] = "observed-version-2"
    # When: The actual observer re-records that package's version, not a pin or LLVM proxy.
    after = runtime.observe_runtime(tmp_path, ())
    consumers = frozenset(
        {
            "rust_cubecl",
            "rust_burn",
            "python_iree",
            "python_jax",
            "mojo",
            "dotnet_educational",
            "quality_tools",
        }
    )
    changed, full = runtime.changed_version_consumers(before, after, consumers)
    # Then: EVERY consumer reruns, including families with no compiler argv pointing at ROCm.
    assert before is not None and after is not None
    assert before.environment_fingerprint != after.environment_fingerprint
    assert changed == consumers and full


def test_should_invalidate_shared_context_when_the_actual_rpm_census_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: Stable own/Python/GPU versions but a changed observed system-package census.
    system_observer = runtime._system_packages
    install_shared_observations(monkeypatch)
    packages = ["actual-package-version-1"]
    monkeypatch.setattr(runtime, "_system_packages", system_observer)
    monkeypatch.setattr(runtime, "_probe", lambda *_args: "\n".join(packages))
    before = runtime.observe_runtime(tmp_path, ())
    packages[:] = ["actual-package-version-2"]
    # When: The production observer rebinds the shared environment fingerprint.
    after = runtime.observe_runtime(tmp_path, ())
    # Then: Dropping RPM data from that fingerprint cannot preserve the old context.
    assert before is not None and after is not None
    assert before.environment_fingerprint != after.environment_fingerprint
    assert before.tool_versions["rpm NEVRA"] != after.tool_versions["rpm NEVRA"]


@pytest.mark.parametrize(
    "key",
    (
        pytest.param("ROCm distributions", id="shared-stack"),
        pytest.param("mojo::compiler", id="own-tool"),
    ),
)
def test_should_refuse_missing_versions_when_strict_release_admission_is_requested(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, key: str
) -> None:
    # Given: An incomplete distribution census cannot stand in for a shared ROCm version.
    with pytest.raises(RegistryError, match="shared ROCm distribution versions are unavailable"):
        tool_versions.rocm_versions(
            {
                "distributions": [
                    [name, "observed"] for name in _ROCM if name != "rocm-sdk-libraries"
                ]
            }
        )
    incomplete = replace(_IDENTITY, tool_versions={**_IDENTITY.tool_versions, key: ""})
    monkeypatch.setattr(release, "validate_quality_registry", lambda *_args: ())
    monkeypatch.setattr(runtime, "observe_runtime", lambda *_args: incomplete)
    # When: Actual strict release admission receives that truthful but incomplete observation.
    with pytest.raises(
        session.AdmissionError, match="release runtime admission unavailable"
    ) as error:
        release._context(tmp_path)
    # Then: No release source record is created from a fake shared version.
    assert str(error.value) == "release runtime admission unavailable"


def test_should_refuse_projection_when_a_context_has_unbound_observation_metadata() -> None:
    # Given: All version strings are nonempty, but the context explicitly remains unbound.
    identity = replace(_IDENTITY, unbound_inputs=("fixture metadata unrecordable",))
    # When: Reuse reaches the reusable-context guard, not the empty-version guard.
    with pytest.raises(RegistryError, match="consumed runtime versions are unavailable"):
        runtime.runtime_projection(identity, frozenset({"quality_tools"}))
    # Then: Fresh capture can describe the observation without authorizing retained reuse.
    assert runtime.runtime_projection(identity, frozenset({"quality_tools"}), for_reuse=False)[
        "unbound_inputs"
    ]


def test_should_bind_own_versions_when_retained_part_inputs_are_recomputed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: A real collected tiny producer and unchanged shared context/source bytes.
    producer = produce(tmp_path, monkeypatch)
    current = replace(
        producer.runtime,
        tool_versions={
            **producer.runtime.tool_versions,
            "python_fixture::fixture-tool": "version-2",
        },
    )
    # When: The actual part-input API recomputes the consumed runtime digest directly.
    original = coverage_part_replay.part_inputs(
        producer.part, producer.root, identity=producer.runtime
    )
    changed = coverage_part_replay.part_inputs(producer.part, producer.root, identity=current)
    # Then: A shared-only projection would miss this owning-tool change despite the selector.
    assert original["runtime"] != changed["runtime"]
    assert {key: value for key, value in original.items() if key != "runtime"} == {
        key: value for key, value in changed.items() if key != "runtime"
    }
