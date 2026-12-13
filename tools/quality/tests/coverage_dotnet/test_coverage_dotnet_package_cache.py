"""Focused controls for .NET coverage tool activation and its package cache."""

from __future__ import annotations

import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pytest
from kamerton_quality.checker_controls import checker_controls
from kamerton_quality.coverage_core import coverage_artifacts
from kamerton_quality.coverage_dotnet import coverage_dotnet, coverage_dotnet_build
from kamerton_quality.coverage_dotnet.coverage_dotnet_mutations import (
    DOTNET_CHILD_EXACT_VALUES,
    DOTNET_CHILD_ROOTS,
    dotnet_child_environment_policy,
)
from kamerton_quality.coverage_execution import coverage_environment

_COVERLET_DESTINATION = "build/coverage/dotnet/offline-feed/coverlet.msbuild.10.1.1.nupkg"
_COVERLET_CACHE_RELATIVE = "coverlet.msbuild/10.1.1/coverlet.msbuild.10.1.1.nupkg"


def _execution() -> dict[str, object]:
    return {
        "environment": dotnet_child_environment_policy(),
        "dotnet_preparation_commands": [
            {
                "argv": ["dotnet", "nuget", "locals", "global-packages", "--list"],
                "environment_id": "dotnet_global_packages_discovery",
                "expected_exit": 0,
                "id": "dotnet_global_packages_query",
                "phase": "activation_before_staging",
            }
        ],
    }


def _coverlet_execution(content: bytes) -> dict[str, object]:
    execution = _execution()
    execution["artifact_staging"] = {
        "destination": _COVERLET_DESTINATION,
        "identity": {
            "artifact": Path(_COVERLET_DESTINATION).name,
            "byte_count": len(content),
            "sha256": coverage_artifacts.sha256_bytes(content),
        },
    }
    return execution


def _make_dotnet_host(tmp_path: Path) -> Path:
    host_path = tmp_path / "runner-bin/dotnet"
    host_path.parent.mkdir()
    host_path.write_bytes(b"host")
    host_path.chmod(0o700)
    return host_path


def _stub_subprocess_run(
    monkeypatch: pytest.MonkeyPatch,
    on_call: Callable[[tuple[str, ...], dict[str, str]], subprocess.CompletedProcess[bytes]],
) -> list[tuple[tuple[str, ...], dict[str, str]]]:
    observed: list[tuple[tuple[str, ...], dict[str, str]]] = []

    def complete(argv: tuple[str, ...], **kwargs: object) -> subprocess.CompletedProcess[bytes]:
        environment = kwargs.get("env")
        assert isinstance(environment, dict)
        observed.append((argv, environment))
        return on_call(argv, environment)

    monkeypatch.setattr(subprocess, "run", complete)
    return observed


def _stub_global_packages_query(
    monkeypatch: pytest.MonkeyPatch, packages_location: Path | str
) -> list[tuple[tuple[str, ...], dict[str, str]]]:
    return _stub_subprocess_run(
        monkeypatch,
        lambda argv, _env: subprocess.CompletedProcess(
            argv, 0, f"global-packages: {packages_location}\n".encode(), b""
        ),
    )


@dataclass(frozen=True, slots=True)
class _StageFixture:
    source_repository: Path
    copied_repository: Path
    global_packages: Path
    package: Path | None
    execution: dict[str, object]


def _stage_fixture_setup(tmp_path: Path, *, package_bytes: bytes | None) -> _StageFixture:
    source_repository = tmp_path / "source"
    source_repository.mkdir()
    copied_repository = tmp_path / "copy"
    copied_repository.mkdir()
    global_packages = tmp_path / "global-packages"
    if package_bytes is None:
        global_packages.mkdir()
        return _StageFixture(
            source_repository=source_repository,
            copied_repository=copied_repository,
            global_packages=global_packages,
            package=None,
            execution=_coverlet_execution(b"x"),
        )
    package = global_packages / _COVERLET_CACHE_RELATIVE
    package.parent.mkdir(parents=True)
    package.write_bytes(package_bytes)
    return _StageFixture(
        source_repository=source_repository,
        copied_repository=copied_repository,
        global_packages=global_packages,
        package=package,
        execution=_coverlet_execution(package_bytes),
    )


def test_should_use_empty_discovery_environment_when_global_packages_is_queried(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a trusted dotnet host and discoverable global-packages directory
    host_path = _make_dotnet_host(tmp_path)
    packages = tmp_path / "global-packages"
    packages.mkdir()
    observed = _stub_global_packages_query(monkeypatch, packages)
    host = coverage_environment.resolve_dotnet_host({"PATH": str(host_path.parent)})

    # When: the closed .NET coverage environment is activated
    activated = coverage_environment.activate_dotnet_environment(
        tmp_path, _execution(), {"PATH": str(host_path.parent)}, host
    )

    # Then: discovery uses the trusted host and the child receives only approved roots
    assert observed[0][0][0] == host_path.resolve().as_posix()
    assert set(observed[0][1]) == {*DOTNET_CHILD_EXACT_VALUES, "DOTNET_CLI_HOME", "PATH", "TMPDIR"}
    assert "NUGET_PACKAGES" not in observed[0][1]
    assert set(activated.child) == {*DOTNET_CHILD_EXACT_VALUES, *DOTNET_CHILD_ROOTS}
    assert activated.child["NUGET_PACKAGES"] == packages.resolve().as_posix()
    assert list((tmp_path / "build/coverage/path").iterdir()) == []


def test_should_refuse_host_resolution_when_runner_path_is_absent() -> None:
    # Given: an empty caller environment with no executable search path
    # When: dotnet host resolution runs without PATH
    with pytest.raises(coverage_dotnet.DotnetToolVersionError):
        # Then: host resolution rejects the absent executable path
        coverage_environment.resolve_dotnet_host({})


def test_should_refuse_global_packages_query_when_result_is_relative(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: global-packages discovery returning a relative cache path
    _stub_global_packages_query(monkeypatch, "relative/cache")
    host = coverage_environment.DotnetHost(tmp_path / "dotnet", 1, "a" * 64)

    # When: the discovered .NET environment is activated
    with pytest.raises(coverage_dotnet.DotnetToolVersionError):
        # Then: activation rejects the non-absolute cache root
        coverage_environment.activate_dotnet_environment(
            tmp_path, _execution(), {"PATH": "runner-bin"}, host
        )


def test_should_report_cold_cache_when_discovered_global_packages_root_is_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: global-packages discovery naming an absent cache directory
    missing = tmp_path / "build/coverage/dotnet/home/.nuget/packages"
    _stub_global_packages_query(monkeypatch, missing)
    host = coverage_environment.DotnetHost(tmp_path / "dotnet", 1, "a" * 64)

    # When: .NET environment activation validates the discovered cache
    with pytest.raises(
        coverage_dotnet_build.DotnetToolCacheMissingError,
        match="COV001_DOTNET_TOOL_CACHE_MISSING",
    ) as caught:
        # Then: activation reports the cold cache without an underlying cause
        coverage_environment.activate_dotnet_environment(
            tmp_path, _execution(), {"PATH": "runner-bin"}, host
        )
    assert caught.value.__cause__ is None


def test_should_prime_closed_cache_and_stage_exact_coverlet_when_activation_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: an exact Coverlet identity and a restore command that populates the cache
    content = b"exact coverlet fixture"
    execution = _coverlet_execution(content)
    host = coverage_environment.DotnetHost(tmp_path / "trusted/dotnet", 1, "a" * 64)

    def populate_cache(
        argv: tuple[str, ...], environment: dict[str, str]
    ) -> subprocess.CompletedProcess[bytes]:
        packages = Path(environment["NUGET_PACKAGES"])
        package = packages / _COVERLET_CACHE_RELATIVE
        package.parent.mkdir(parents=True)
        package.write_bytes(content)
        return subprocess.CompletedProcess(argv, 0)

    observed = _stub_subprocess_run(monkeypatch, populate_cache)

    # When: the closed cache is primed and Coverlet is staged
    activated = coverage_environment.prime_dotnet_cache(tmp_path, execution, {}, host)
    coverage_dotnet_build.stage_coverlet(tmp_path, execution, activated.global_packages)

    # Then: restore uses the exact command and the authenticated package is copied
    assert observed[0][0] == (
        host.path.as_posix(),
        "restore",
        "src/dotnet/Kamerton.slnx",
        "--locked-mode",
        "--no-http-cache",
        "--disable-build-servers",
        "--source",
        "https://api.nuget.org/v3/index.json",
        "--no-logo",
    )
    assert set(observed[0][1]) == {*DOTNET_CHILD_EXACT_VALUES, *DOTNET_CHILD_ROOTS}
    assert all(
        (tmp_path / relative).is_dir()
        for relative in (
            "build/coverage/dotnet/home",
            "build/coverage/path",
            "build/coverage/tmp",
        )
    )
    assert (tmp_path / _COVERLET_DESTINATION).read_bytes() == content


@pytest.mark.parametrize(
    ("environment", "error"),
    (
        ({"directorybuildpropspath": "x"}, coverage_environment.DotnetPropsInjectionError),
        ({"DotNet_Root": "x"}, coverage_environment.DotnetSdkRedirectError),
        ({"COVERLET_OUTPUT": "x"}, coverage_environment.DotnetEnvironmentError),
        ({"vstest_filter": "x"}, coverage_environment.DotnetTestFilterError),
    ),
    ids=("props", "sdk", "semantic", "test-filter"),
)
def test_should_reject_semantic_override_when_name_matches_case_insensitively(
    environment: dict[str, str], error: type[ValueError]
) -> None:
    # Given: one protected environment name expressed with adversarial casing
    # When: caller overrides are checked case-insensitively
    with pytest.raises(error):
        # Then: the protected semantic override is rejected
        coverage_environment.reject_caller_overrides(environment)


def test_should_require_global_cache_even_when_staged_coverlet_already_exists(
    tmp_path: Path,
) -> None:
    # Given: a staged Coverlet package but an empty authenticated global cache
    content = b"coverlet"
    staged = tmp_path / _COVERLET_DESTINATION
    staged.parent.mkdir(parents=True)
    staged.write_bytes(content)
    global_packages = tmp_path / "global-packages"
    global_packages.mkdir()
    execution = _coverlet_execution(content)

    # When: Coverlet staging validates its cache source
    with pytest.raises(coverage_dotnet_build.DotnetToolCacheMissingError):
        # Then: staging rejects the missing cached package despite existing residue
        coverage_dotnet_build.stage_coverlet(tmp_path, execution, global_packages)


def test_should_stage_fixture_coverlet_when_repository_build_residue_is_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: clean source and copied repositories plus an exact cached Coverlet package
    host_path = _make_dotnet_host(tmp_path)
    fixture = _stage_fixture_setup(tmp_path, package_bytes=b"exact coverlet fixture")
    assert fixture.package is not None
    _stub_global_packages_query(monkeypatch, fixture.global_packages)

    # When: the mutation fixture stages Coverlet into the copied repository
    checker_controls._stage_fixture_coverlet(
        fixture.copied_repository,
        fixture.source_repository,
        fixture.execution,
        {"PATH": host_path.parent.as_posix()},
    )

    # Then: only the copied repository receives the authenticated package bytes
    assert not (fixture.source_repository / _COVERLET_DESTINATION).exists()
    assert (fixture.copied_repository / _COVERLET_DESTINATION).read_bytes() == (
        fixture.package.read_bytes()
    )


def test_should_refuse_fixture_coverlet_when_activated_global_packages_is_cold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: clean fixture repositories and an activated cache without Coverlet
    host_path = _make_dotnet_host(tmp_path)
    fixture = _stage_fixture_setup(tmp_path, package_bytes=None)
    _stub_global_packages_query(monkeypatch, fixture.global_packages)

    # When: fixture staging attempts to source Coverlet from the cold cache
    with pytest.raises(
        coverage_dotnet_build.DotnetToolCacheMissingError,
        match="COV001_DOTNET_TOOL_CACHE_MISSING",
    ):
        # Then: staging reports the missing tool and leaves no copied artifact
        checker_controls._stage_fixture_coverlet(
            fixture.copied_repository,
            fixture.source_repository,
            fixture.execution,
            {"PATH": host_path.parent.as_posix()},
        )
    assert not (fixture.copied_repository / _COVERLET_DESTINATION).exists()


def test_should_stage_fixture_coverlet_when_sanitized_child_exposes_authenticated_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a sanitized child environment exposing an authenticated cache explicitly
    empty_path = tmp_path / "empty-path"
    empty_path.mkdir()
    fixture = _stage_fixture_setup(tmp_path, package_bytes=b"exact coverlet fixture")
    assert fixture.package is not None

    def reject_query(_environment: object) -> object:
        raise AssertionError("the sanitized child must not query through its empty PATH")

    monkeypatch.setattr(coverage_environment, "resolve_dotnet_host", reject_query)

    # When: fixture staging uses the inherited authenticated cache root
    checker_controls._stage_fixture_coverlet(
        fixture.copied_repository,
        fixture.source_repository,
        fixture.execution,
        {
            "NUGET_PACKAGES": fixture.global_packages.as_posix(),
            "PATH": empty_path.as_posix(),
        },
    )

    # Then: Coverlet is copied without querying through the empty child PATH
    assert (fixture.copied_repository / _COVERLET_DESTINATION).read_bytes() == (
        fixture.package.read_bytes()
    )


@pytest.mark.parametrize(
    "cache_shape",
    (
        pytest.param("relative", id="relative"),
        pytest.param("symlink", id="symlink"),
    ),
)
def test_should_refuse_fixture_coverlet_when_inherited_cache_is_not_canonical(
    tmp_path: Path, cache_shape: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: an inherited cache root that is relative or symlinked
    source_repository = tmp_path / "source"
    source_repository.mkdir()
    copied_repository = tmp_path / "copy"
    copied_repository.mkdir()
    real_cache = tmp_path / "real-cache"
    real_cache.mkdir()
    inherited = Path("relative-cache")
    if cache_shape == "relative":
        (tmp_path / inherited).mkdir()
        monkeypatch.chdir(tmp_path)
    else:
        inherited = tmp_path / "cache-link"
        inherited.symlink_to(real_cache, target_is_directory=True)

    # When: fixture staging validates the inherited cache root
    with pytest.raises(
        coverage_dotnet_build.DotnetToolCacheMissingError,
        match="COV001_DOTNET_TOOL_CACHE_MISSING",
    ):
        # Then: staging rejects the non-canonical cache location
        checker_controls._stage_fixture_coverlet(
            copied_repository,
            source_repository,
            _execution(),
            {"NUGET_PACKAGES": inherited.as_posix()},
        )


def test_should_forward_answers_root_into_dotnet_child_but_not_discovery_when_configured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a trusted dotnet host, discoverable packages, and an external canonical answers root.
    host_path = _make_dotnet_host(tmp_path)
    packages = tmp_path / "global-packages"
    packages.mkdir()
    answers = (tmp_path / "external-answers").resolve()
    answers.mkdir()
    observed = _stub_global_packages_query(monkeypatch, packages)
    runner = {"PATH": str(host_path.parent), "KAMERTON_ANSWERS_ROOT": answers.as_posix()}
    host = coverage_environment.resolve_dotnet_host(runner)
    # When: the closed .NET coverage environment activates with the external answers root.
    activated = coverage_environment.activate_dotnet_environment(
        tmp_path, _execution(), runner, host
    )
    # Then: global-packages discovery stays minimal while the child carries the answers root.
    assert "KAMERTON_ANSWERS_ROOT" not in observed[0][1]
    assert "KAMERTON_ANSWERS_ROOT" not in activated.discovery
    assert activated.child["KAMERTON_ANSWERS_ROOT"] == answers.as_posix()
