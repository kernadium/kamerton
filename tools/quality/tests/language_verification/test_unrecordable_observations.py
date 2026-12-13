"""Unrecordable metadata is never a version; missing execution hosts still refuse."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from kamerton_quality.coverage_evidence import coverage_part_replay, coverage_raw_reuse
from kamerton_quality.coverage_execution import coverage_execution
from kamerton_quality.development import development_runtime as runtime
from kamerton_quality.gate_registry import RegistryError
from kamerton_quality.language_verification import session, tool_versions

from tools.quality.tests.language_verification.version_observation_support import (
    install_metadata_hosts,
    install_shared_observations,
)


def test_should_record_unknown_when_present_python_inventory_cannot_be_observed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: A real executable fixture host whose distribution observation fails.
    host = tmp_path / "sdk/bin/python"
    host.parent.mkdir(parents=True)
    host.symlink_to(sys.executable)

    def unavailable(*_args: object) -> dict[str, object]:
        raise RuntimeError("fixture inventory observation failed")

    monkeypatch.setattr(runtime, "_python_inventory", unavailable)
    # When: The recorder reaches the actual failed-inventory branch for this owner.
    observed = runtime._python_versions(
        tmp_path, {(str(host), "-m", "pytest"): frozenset({"python_iree"})}
    )
    # Then: A diagnostic constant cannot become a reusable installed version.
    assert observed == {"python_iree::sdk/bin/python": ""}


@pytest.mark.parametrize(
    "kind", (pytest.param("tool", id="required-tool"), pytest.param("python", id="required-python"))
)
def test_should_refuse_registered_host_lookup_when_an_execution_host_is_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    # Given: The selected required execution host is absent, not merely missing a version.
    monkeypatch.setattr("shutil.which", lambda _name: None)
    # When: The actual executable-lookup branches run without a guessed fallback.
    with pytest.raises(runtime.RequiredRuntimeError, match=r"registered .* is absent") as error:
        if kind == "python":
            runtime._python_host(tmp_path, tmp_path, "missing-python")
        else:
            runtime._observed_version(tmp_path, ("cmake", "--version"))
    # Then: No required-host absence is admitted as an empty or constant version.
    expected = (
        "registered Python executable is absent"
        if kind == "python"
        else "registered executable is absent: cmake"
    )
    assert str(error.value) == expected


@pytest.mark.parametrize(
    "exists",
    (
        pytest.param(False, id="absent-qualified-host"),
        pytest.param(True, id="nonexecutable-qualified-host"),
    ),
)
def test_should_refuse_python_path_when_the_registered_qualified_host_is_not_executable(
    tmp_path: Path, exists: bool
) -> None:
    # Given: Registered Python recipes select paths, not only names resolved by PATH.
    host = tmp_path / "sdk/bin/python"
    host.parent.mkdir(parents=True)
    if exists:
        host.write_text("not an executable\n")
        host.chmod(0o644)
    # When: The actual qualified-host admission check runs.
    with pytest.raises(runtime.RequiredRuntimeError) as error:
        runtime._python_host(tmp_path, tmp_path, str(host))
    # Then: No path-qualified absence or nonexecutable file is accepted as a selected host.
    assert str(error.value) == f"registered Python executable is absent: {host}"


@pytest.mark.parametrize(
    "missing",
    (
        pytest.param("tool", id="own-version-unrecordable"),
        pytest.param("gpu", id="gpu-metadata-unrecordable"),
    ),
)
def test_should_preserve_observation_when_a_present_runtime_has_unrecordable_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, missing: str
) -> None:
    # Given: Execution hosts exist, but one metadata observer cannot record a version.
    install_shared_observations(monkeypatch)
    if missing == "tool":
        monkeypatch.setattr(
            runtime, "_tools_and_python", lambda *_args: {"python": "shared", "mojo::compiler": ""}
        )
    else:

        def unavailable() -> str:
            raise RegistryError("fixture GPU metadata unavailable")

        monkeypatch.setattr(runtime, "_gpu_identity", unavailable)
    # When: The real outer observer records a truthful incomplete observation.
    observed = runtime.observe_runtime(tmp_path, ())
    # Then: Only affected consumers rerun; the observation is not erased as a whole-run abort.
    assert observed is not None and observed.observed() and not observed.complete()
    owners = frozenset({"mojo", "python_jax"})
    assert runtime.changed_version_consumers(observed, observed, owners) == (
        (frozenset({"mojo"}), False) if missing == "tool" else (owners, True)
    )


def test_should_refuse_development_admission_when_runtime_observation_is_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: Current source is admitted but no current runtime observation exists.
    monkeypatch.setattr(session, "validate_quality_registry", lambda *_args: ())
    monkeypatch.setattr(coverage_raw_reuse, "source_environment", lambda *_args: {})
    monkeypatch.setattr(runtime, "observe_runtime", lambda *_args: None)
    reached: list[str] = []
    monkeypatch.setattr(
        coverage_part_replay, "require_part_policy", lambda *_args: reached.append("policy")
    )
    monkeypatch.setattr(
        coverage_execution, "_prepare_environment", lambda *_args, **_kwargs: (None, ())
    )
    # When: Actual development admission handles the unavailable runtime.
    with pytest.raises(session.AdmissionError) as error:
        session.admit(tmp_path, tmp_path / "attempt")
    # Then: Neither collector preparation nor a Session with runtime=None is admitted.
    assert (
        str(error.value)
        == "source/runtime admission: ValueError: current runtime observation is unavailable"
    )
    assert reached == []


def test_should_record_unknown_when_present_host_version_probe_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: Host discovery succeeds but that host's metadata-only version query fails.
    monkeypatch.setattr("shutil.which", lambda _name: sys.executable)

    def failed(*_args: object) -> str:
        raise RuntimeError("fixture version probe failure")

    monkeypatch.setattr(runtime, "_probe", failed)
    # When: The real failed-probe handler produces the recorded observation.
    observed = runtime._observed_version(tmp_path, ("cmake", "--version"))
    # Then: It records unknown, not a reusable string such as 'unavailable'.
    assert observed == ""


def test_should_record_unknown_when_a_present_registered_host_has_no_version_mapping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: An existing registered host whose version CLI has not been mapped.
    calls = install_metadata_hosts(tmp_path, monkeypatch)
    command = ("unmapped-host", "check")
    # When: The real command mapper refuses to invent a --version invocation.
    observed = runtime._tools_and_python(tmp_path, (command,), {command: frozenset({"mojo"})})
    # Then: The owner's version remains unknown and that host was never probed/guessed.
    assert observed["mojo::unmapped-host"] == ""
    assert calls == ["java"]


@pytest.mark.parametrize(
    ("tool", "owners"),
    (pytest.param("cmake", ("cpp_hip", "cpp_kokkos", "julia"), id="three-cmake-consumers"),),
)
def test_should_union_every_probe_owner_when_distinct_registered_recipes_share_one_host(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tool: str, owners: tuple[str, ...]
) -> None:
    # Given: Distinct registered env prefixes select the same physical version query.
    calls = install_metadata_hosts(tmp_path, monkeypatch)
    commands = tuple(("env", "FIXTURE_OWNER=" + owner, tool, "check") for owner in owners)
    consumers: dict[tuple[str, ...], frozenset[str]] = {
        command: frozenset({owner}) for command, owner in zip(commands, owners, strict=True)
    }
    # When: The recorder deduplicates execution but unions the actual consumers.
    observed = runtime._tools_and_python(tmp_path, commands, consumers)
    # Then: Last-wins ownership would lose a required record and fail this exact census.
    assert {key: value for key, value in observed.items() if key.endswith(tool + " --version")} == {
        owner + "::" + tool + " --version": "observed-version" for owner in owners
    }
    assert calls.count(tool) == 1


def test_should_record_all_package_consumers_when_selected_kokkos_metadata_is_available(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: A selected installed package and all actual source-fixture consumers.
    install_metadata_hosts(tmp_path, monkeypatch)
    metadata = tmp_path / "lib64/cmake/Kokkos/KokkosConfigVersion.cmake"
    metadata.parent.mkdir(parents=True)
    metadata.write_text('set(PACKAGE_VERSION "5.2.2")\n')
    command = ("cmake", "-DCMAKE_PREFIX_PATH=" + str(tmp_path))
    owners = frozenset({"cpp_kokkos", "quality_tools", "smoke_harness"})
    # When: The actual package-recording path reads version metadata, not SDK bytes.
    observed = runtime._tools_and_python(tmp_path, (command,), {command: owners})
    # Then: Deleting the recorder or narrowing it to only the engine loses real consumers.
    assert {key: value for key, value in observed.items() if key.endswith("::Kokkos")} == {
        owner + "::Kokkos": "5.2.2" for owner in owners
    }


def test_should_record_unknown_when_selected_kokkos_versions_are_ambiguous(tmp_path: Path) -> None:
    # Given: Two selected CMake prefixes advertise different package versions.
    prefixes = (tmp_path / "first", tmp_path / "second")
    for prefix, version in zip(prefixes, ("5.2.2", "5.2.3"), strict=True):
        metadata = prefix / "lib64/cmake/Kokkos/KokkosConfigVersion.cmake"
        metadata.parent.mkdir(parents=True)
        metadata.write_text(f'set(PACKAGE_VERSION "{version}")\n')
    # When: The existing ambiguity check examines both bounded metadata paths.
    observed = tool_versions.kokkos_version(
        (("cmake", "-DCMAKE_PREFIX_PATH=" + ";".join(map(str, prefixes))),)
    )
    # Then: Selecting the first available version cannot silently make the context reusable.
    assert observed == ""


def test_should_limit_uncertainty_when_one_selected_kokkos_config_is_unreadable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: Execution hosts exist, but one engine's bounded package-version file is unreadable.
    install_metadata_hosts(tmp_path, monkeypatch)
    metadata = tmp_path / "lib64/cmake/Kokkos/KokkosConfigVersion.cmake"
    metadata.parent.mkdir(parents=True)
    metadata.write_text('set(PACKAGE_VERSION "5.2.2")\n')
    original = Path.read_text

    def read(path: Path, encoding: str | None = None, errors: str | None = None) -> str:
        if path == metadata:
            raise PermissionError("fixture package metadata denied")
        return original(path, encoding=encoding, errors=errors)

    monkeypatch.setattr(Path, "read_text", read)
    command = ("cmake", "-DCMAKE_PREFIX_PATH=" + str(tmp_path))
    owners = frozenset({"cpp_kokkos", "quality_tools", "smoke_harness"})
    # When: Metadata capture describes all owners without inventing a package version.
    observed = runtime._tools_and_python(tmp_path, (command,), {command: owners})
    identity = runtime.RuntimeIdentity("sha256:" + "1" * 64, observed, "kernel", "driver")
    # Then: Fresh all-owner capture works; only consumers lose retention, not unrelated engines.
    assert runtime.runtime_projection(identity, owners, for_reuse=False)["tool_versions"]
    assert not identity.reusable(owners)
    assert identity.reusable(frozenset({"python_jax"}))


def test_should_require_complete_identity_when_present_host_version_is_unrecordable() -> None:
    # Given: A truthful observation with one unrecordable own-tool version.
    identity = runtime.RuntimeIdentity(
        "sha256:" + "1" * 64, {"mojo::compiler": ""}, "kernel", "driver"
    )
    # When: Admission-independent observation and strict release completeness are distinguished.
    observed, admitted_release = identity.observed(), identity.complete()
    # Then: Development can rerun the consumer, but release or reuse cannot certify a fake version.
    assert observed and not admitted_release
    assert not identity.reusable(frozenset({"mojo"}))
    with pytest.raises(RegistryError, match="consumed runtime versions are unavailable"):
        runtime.runtime_projection(identity, frozenset({"mojo"}))
