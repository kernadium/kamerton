"""Synthetic raw-byte lifecycle controls, never engine qualification evidence."""

import shutil
import subprocess
from collections.abc import Mapping
from pathlib import Path

import pytest
from kamerton_build import shared_tools
from kamerton_quality.coverage_core.coverage_gate import CoverageError
from kamerton_quality.coverage_evidence import coverage_evidence, coverage_observations
from kamerton_quality.coverage_evidence import coverage_raw_bindings as bindings
from kamerton_quality.coverage_execution import (
    coverage_environment,
    coverage_environment_hosts,
    coverage_round_state,
)

_REPORTS = (
    ("python", bindings.PYTHON_RAW_PATH),
    ("python_canonical_suite", bindings.PYTHON_CANONICAL_SUITE_RAW_PATH),
    ("dotnet", bindings.DOTNET_RAW_PATH),
    ("rust", bindings.RUST_RAW_PATH),
    ("cpp", bindings.CPP_RAW_PATH),
    ("julia", bindings.JULIA_RAW_PATH),
    ("julia_reactant_bridge", bindings.JULIA_BRIDGE_RAW_PATH),
)


@pytest.mark.parametrize(
    "failure", ["none", "export", "symlink"], ids=["preserved", "failed-export", "symlink"]
)
def test_should_preserve_native_bytes_and_paths_when_the_existing_exporter_finishes(
    tmp_path: Path, failure: str
) -> None:
    # Given: a tiny synthetic collection tree, executed by the genuine pinned exporter/runtime.
    source = Path(__file__).resolve().parents[4]
    package = "src/julia/Kamerton"
    fixture = tmp_path / package
    for directory in ("src", "ext", "bin", "test"):
        (fixture / directory).mkdir(parents=True)
    exporter = fixture / "native_lcov.jl"
    shutil.copyfile(source / package / "native_lcov.jl", exporter)
    for name in ("quality.jl", "source_audit.jl", "reactant_deprecation_guard.jl"):
        (fixture / name).write_bytes(b"value = 1\n")
    payloads = {}
    for pid, directory in enumerate(("src", "ext", "bin", "test"), start=41):
        path = fixture / directory / "control.jl"
        path.write_bytes(b"value = 1\n")
        raw = path.with_name(f"{path.name}.{pid}.cov")
        raw.write_bytes(b"        1 value = 1\n")
        payloads[raw.relative_to(tmp_path).as_posix()] = raw.read_bytes()
    unrelated = fixture / "src/unrelated.jl.99.cov"
    unrelated.write_bytes(b"unknown source output must remain\n")
    output = tmp_path / "build/coverage/julia/coverage.info"
    if failure == "export":
        output.parent.mkdir(parents=True)
        output.write_bytes(b"existing output\n")
    elif failure == "symlink":
        (fixture / "test/alias").symlink_to(fixture / "src", target_is_directory=True)
    host, child = _native_export_environment(source)
    # When: the unchanged native collection entrypoint exports or refuses that exact fixture.
    result = subprocess.run(
        (
            str(host),
            "--startup-file=no",
            "--history-file=no",
            "--threads=1",
            "--compiled-modules=no",
            f"--project={source / package / 'environments/quality'}",
            str(exporter),
            "build/coverage/julia/coverage.info",
        ),
        env=child,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    # Then: failure retains raw; successful LCOV publication removes only consumed raw.
    captures = tuple((output.parent / "native-cov").glob("capture-*"))
    if failure != "none":
        assert result.returncode != 0, result.stdout + result.stderr
        expected_error = (
            "native LCOV output already exists"
            if failure == "export"
            else "native coverage source entry is a symlink"
        )
        assert expected_error in result.stderr
        assert not captures
        assert all((tmp_path / path).read_bytes() == content for path, content in payloads.items())
    else:
        assert result.returncode == 0, result.stdout + result.stderr
        assert not captures and output.is_file()
        lcov = output.read_text()
        for relative in payloads:
            source_record = f"SF:{relative.rsplit('.', 2)[0]}\n"
            # Tests produce raw counters, but only production sources enter the LCOV denominator.
            assert (source_record in lcov) == ("/test/" not in relative)
            assert not (tmp_path / relative).exists()
    assert unrelated.read_bytes() == b"unknown source output must remain\n"


def _native_export_environment(source: Path) -> tuple[Path, Mapping[str, str]]:
    host = Path(coverage_environment_hosts.selected_test_executable(source, "julia")).resolve(
        strict=True
    )
    runner = {
        **shared_tools.julia_child_environment(source),
        "KAMERTON_SOURCE_COMMIT": "a" * 40,
        "KAMERTON_SOURCE_TREE": "b" * 40,
    }
    return coverage_environment.julia_native_child({"PATH": ""}, runner, host=host)


@pytest.mark.parametrize(
    "changed",
    [name for name, _ in _REPORTS],
    ids=["python", "python-canonical-suite", "dotnet", "rust", "cpp", "julia", "julia-bridge"],
)
def test_should_refuse_changed_prior_raw_when_julia_follows_all_current_languages(
    tmp_path: Path, changed: str
) -> None:
    # Given: synthetic raw bytes for every collector, not physical receipts.
    for name, relative in _REPORTS:
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(name.encode())
    prior = bindings.receipt_raw_binding(tmp_path, True, True, True, ("cpp",))
    native = bindings.updated_raw_binding(tmp_path, bindings.JULIA_COLLECTION_COMMAND_ID, prior)
    complete = bindings.updated_raw_binding(
        tmp_path, bindings.JULIA_BRIDGE_COLLECTION_COMMAND_ID, native
    )
    assert complete == bindings.receipt_raw_binding(tmp_path, True, True, True, ("cpp", "julia"))
    # When: one collected raw changes before final verification.
    path = tmp_path / dict(_REPORTS)[changed]
    path.write_bytes(path.read_bytes() + b"changed")
    # Then: prior mutations fire the bridge join; a bridge mutation fires final equality.
    if changed == "julia_reactant_bridge":
        assert complete != bindings.receipt_raw_binding(
            tmp_path, True, True, True, ("cpp", "julia")
        )
    else:
        with pytest.raises(bindings.CoverageArtifactError, match="changed before"):
            bindings.updated_raw_binding(
                tmp_path, bindings.JULIA_BRIDGE_COLLECTION_COMMAND_ID, native
            )


@pytest.mark.parametrize(
    "native", [pytest.param(True, id="native-only"), pytest.param(False, id="bridge-only")]
)
def test_should_refuse_partial_pair_when_julia_execution_evidence_is_bound(native: bool) -> None:
    # Given: exactly one side of the mandatory native/bridge pair.
    evidence = coverage_observations.SupplementalExecutionEvidence(
        {},
        julia_raw_bytes=b"native" if native else None,
        julia_bridge_raw_bytes=None if native else b"bridge",
    )
    # When: the existing execution receipt attempts to bind that partial pair.
    with pytest.raises(CoverageError, match="partial Julia"):
        coverage_observations._raw_binding(b"python", evidence)
    # Then: neither collector can stand in for the other.
    assert (evidence.julia_raw_bytes is None) != (evidence.julia_bridge_raw_bytes is None)


def test_should_enumerate_both_julia_extras_when_the_retained_denominator_is_read(
    tmp_path: Path,
) -> None:
    # Given: both Julia retained objects and an unrelated object.
    names = (bindings.JULIA_RETAINED_NAME, bindings.JULIA_BRIDGE_RETAINED_NAME)
    for name in (*names, "unexpected.raw"):
        (tmp_path / name).write_bytes(b"synthetic")
    # When: the actual retained-denominator owner enumerates known extras.
    extras = coverage_round_state.known_evidence_extras(tmp_path)
    # Then: both collectors join once; unknown files are not silently admitted.
    assert extras == names
    assert "unexpected.raw" not in extras


@pytest.mark.parametrize(
    "active", [pytest.param(False, id="unselected"), pytest.param(True, id="selected")]
)
def test_should_require_input_when_the_julia_retention_route_is_selected(
    tmp_path: Path, active: bool
) -> None:
    # Given: a synthetic request without any authenticated Julia input or report.
    request = coverage_evidence.RetentionRequest(
        tmp_path,
        tmp_path / "raw",
        tmp_path / "output",
        "0" * 64,
        {},
        (),
        ("julia",) if active else (),
        tmp_path / "check",
        tmp_path / "mutation",
        tmp_path / "execution",
    )
    # When: the owning language loader resolves selected versus absent engine scope.
    if active:
        with pytest.raises(CoverageError, match="active Julia native/bridge"):
            coverage_evidence._load_julia(request)
    else:
        assert coverage_evidence._load_julia(request) == (None, None)
    # Then: selecting an engine never manufactures evidence from the missing optional input.
    assert request.julia_input is None
