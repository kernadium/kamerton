"""Exact retained Cargo unit-layout shapes and flat-layout refusal controls; no compiler."""

from __future__ import annotations

from pathlib import Path

import pytest
from kamerton_build.adapters import rust_source_inputs as inputs
from kamerton_smoke.source_inputs import SourceInputError

_UNIT = "0123456789abcdef"


@pytest.mark.parametrize(
    ("kind", "artifact_name", "dep_name"),
    [
        pytest.param(
            "custom-build", "build_script_build", "build_script_build.d", id="build-script"
        ),
        pytest.param(
            "lib", f"libcurrent-{_UNIT}.rmeta", f"current-{_UNIT}.d", id="library-metadata"
        ),
        pytest.param(
            "bin", f"libcurrent-{_UNIT}.rmeta", f"current-{_UNIT}.d", id="binary-metadata"
        ),
        pytest.param(
            "proc-macro", f"libcurrent-{_UNIT}.so", f"current-{_UNIT}.d", id="proc-macro-library"
        ),
        pytest.param(
            "proc-macro",
            f"libcurrent-{_UNIT}.rmeta",
            f"current-{_UNIT}.d",
            id="proc-macro-test-metadata",
        ),
        pytest.param("bin", f"current-{_UNIT}", f"current-{_UNIT}.d", id="binary-unit"),
        pytest.param("lib", f"current-{_UNIT}", f"current-{_UNIT}.d", id="library-test-unit"),
    ],
)
def test_should_follow_exact_unit_sibling_when_current_cargo_publishes_an_output(
    tmp_path: Path,
    kind: str,
    artifact_name: str,
    dep_name: str,
) -> None:
    # Given: the package/unit/out artifact and sibling rules observed in the retained nightly check.
    directory = tmp_path / "debug/build/current-package" / _UNIT / "out"
    directory.mkdir(parents=True)
    artifact = directory / artifact_name
    artifact.write_bytes(b"actual artifact")
    dep_info = directory / dep_name
    dep_info.write_text(f"{artifact}: source.rs\n")
    row = {
        "filenames": [str(artifact)],
        "target": {
            "kind": [kind],
            "name": "build-script-build" if kind == "custom-build" else "current",
        },
    }
    # When: Cargo's exact current artifact is inspected before its dep-info is removed.
    selected = inputs.artifact_dep_info(row)
    dep_info.unlink()
    (directory / "unrelated.d").write_text("old: old.rs\n")
    # Then: only the exact sibling authenticates the artifact, not a remaining neighbor.
    assert selected == (dep_info,)
    with pytest.raises(SourceInputError, match="no exact compiler dep-info"):
        inputs.artifact_dep_info(row)


@pytest.mark.parametrize(
    "fault",
    [
        pytest.param("wrong-flat-name", id="wrong-flat-name"),
        pytest.param("symlink-depinfo", id="symlink-depinfo"),
        pytest.param("symlink-output", id="symlink-output"),
    ],
)
def test_should_refuse_unit_evidence_when_exact_files_are_stale_or_redirected(
    tmp_path: Path,
    fault: str,
) -> None:
    # Given: a current unit metadata row, with mismatched-name or symlinked evidence.
    directory = tmp_path / "debug/build/current-package" / _UNIT / "out"
    directory.mkdir(parents=True)
    artifact = directory / f"libcurrent-{_UNIT}.rmeta"
    artifact.write_bytes(b"current")
    exact = directory / f"current-{_UNIT}.d"
    wrong = directory / f"libcurrent-{_UNIT}.d"
    wrong.write_text("old: old.rs\n")
    if fault == "symlink-depinfo":
        exact.symlink_to(wrong)
    elif fault == "symlink-output":
        actual = directory / "actual-output"
        artifact.rename(actual)
        artifact.symlink_to(actual)
        exact.write_text("current: source.rs\n")
    # When: the current metadata row identifies the artifact with faulty evidence.
    row = {"filenames": [str(artifact)], "target": {"kind": ["lib"], "name": "current"}}
    # Then: old filename guesses or redirection cannot authenticate that artifact.
    with pytest.raises(SourceInputError):
        inputs.artifact_dep_info(row)


@pytest.mark.parametrize(
    ("layout", "target_name", "directory_name"),
    [
        pytest.param("flat", "current-binary", "deps", id="flat"),
        pytest.param(
            "unit",
            "closure-control",
            "build/closure-control/6b5bafcbbecf1578/out",
            id="tiny-uplifted",
        ),
        pytest.param(
            "unit",
            "kamerton-engine-rust_cubecl",
            "build/kamerton-cubecl/622140861efccf90/out",
            id="cubecl-uplifted",
        ),
        pytest.param(
            "unit",
            "kamerton-engine-rust_educational",
            "build/kamerton-educational/a68e65930a7bc486/out",
            id="educational-uplifted",
        ),
    ],
)
@pytest.mark.parametrize(
    "fault",
    [
        pytest.param("none", id="none"),
        pytest.param("missing", id="missing"),
        pytest.param("ambiguous", id="ambiguous"),
        pytest.param("same-bytes", id="same-bytes"),
        pytest.param("symlink", id="symlink"),
    ],
)
def test_should_bind_only_unique_samefile_binary_when_canonical_output_has_an_alias(
    tmp_path: Path,
    layout: str,
    target_name: str,
    directory_name: str,
    fault: str,
) -> None:
    # Given: flat deps or actual tiny/shipping uplifted canonical-to-compiler output shapes.
    canonical = tmp_path / "debug" / target_name
    canonical.parent.mkdir()
    canonical.write_bytes(b"current binary")
    directory = canonical.parent / directory_name
    directory.mkdir(parents=True)
    stem = target_name.replace("-", "_")
    alias = directory / (f"{stem}-{_UNIT}" if layout == "flat" else stem)
    if fault == "same-bytes":
        alias.write_bytes(canonical.read_bytes())
    elif fault == "symlink":
        alias.symlink_to(canonical)
    elif fault != "missing":
        alias.hardlink_to(canonical)
    elif layout == "unit":
        decoy = directory / f"{stem}-{directory.parent.name}"
        decoy.hardlink_to(canonical)
        decoy.with_name(decoy.name + ".d").write_text("old: old.rs\n")
    dep_info = alias.with_name(alias.name + ".d")
    dep_info.write_text("current: source.rs\n")
    (canonical.parent / (target_name + ".d")).write_text("old: old.rs\n")
    if fault == "ambiguous":
        other = (
            directory / f"{stem}-1111111111111111"
            if layout == "flat"
            else directory.parents[1] / "1111111111111111/out" / stem
        )
        other.parent.mkdir(parents=True, exist_ok=True)
        other.hardlink_to(canonical)
        other.with_name(other.name + ".d").write_text("other: other.rs\n")
    # When: a metadata row names the canonical binary rather than its compiler alias.
    row = {"filenames": [str(canonical)], "target": {"kind": ["bin"], "name": target_name}}
    # Then: only one samefile alias is accepted; stale rules or matching bytes do not substitute.
    if fault == "none":
        assert inputs.artifact_dep_info(row) == (dep_info,)
    else:
        with pytest.raises(SourceInputError, match="unique exact linked"):
            inputs.artifact_dep_info(row)


@pytest.mark.parametrize(
    "layout", [pytest.param("flat", id="flat"), pytest.param("unit", id="unit")]
)
@pytest.mark.parametrize(
    "fault",
    [
        pytest.param("none", id="none"),
        pytest.param("missing", id="missing"),
        pytest.param("symlink", id="symlink"),
        pytest.param("implicit", id="implicit"),
    ],
)
def test_should_read_only_current_build_script_log_when_cargo_layout_selects_it(
    tmp_path: Path,
    layout: str,
    fault: str,
) -> None:
    # Given: current and misleading alternate logs beside the exact emitted build-script OUT_DIR.
    package = tmp_path / "src/package"
    package.mkdir(parents=True)
    manifest = package / "Cargo.toml"
    manifest.write_text("[package]\nname='current-package'\n")
    base = tmp_path / "target/debug/build"
    directory = (
        base / ("current-package-" + _UNIT) / "out"
        if layout == "flat"
        else base / "current-package" / _UNIT / "out"
    )
    directory.mkdir(parents=True)
    chosen = directory.parent / ("output" if layout == "flat" else "run/stdout")
    wrong = directory.parent / ("run/stdout" if layout == "flat" else "output")
    chosen.parent.mkdir(parents=True, exist_ok=True)
    wrong.parent.mkdir(parents=True, exist_ok=True)
    wrong.write_text("cargo::rerun-if-changed=stale.rs\n")
    if fault == "symlink":
        chosen.symlink_to(wrong)
    elif fault != "missing":
        chosen.write_text(
            "no declared inputs\n"
            if fault == "implicit"
            else "cargo::rerun-if-changed=assets/current.rs\n"
        )
    # When: the emitted OUT_DIR and metadata package select the current build-script log.
    row = {"package_id": "current", "out_dir": str(directory)}
    packages = {"current": {"manifest_path": str(manifest)}}
    # Then: only the current log provides inputs, with no fallback to the stale alternative.
    if fault == "none":
        assert tuple(inputs._script_inputs(tmp_path, row, packages)) == (
            package / "assets/current.rs",
        )
    else:
        with pytest.raises(SourceInputError):
            inputs._script_inputs(tmp_path, row, packages)
