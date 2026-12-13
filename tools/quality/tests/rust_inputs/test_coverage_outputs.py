"""Pure warm-cache ownership and complete debug-profile census controls."""

from pathlib import Path

import pytest
from kamerton_quality.coverage_rust_build import outputs
from kamerton_smoke.source_inputs import SourceInputError


@pytest.mark.parametrize("retain_own", [False, True], ids=["scoped-clean", "own-output-stale"])
def test_should_preserve_external_custom_build_cache_when_workspace_cleanup_is_scoped(
    tmp_path: Path,
    retain_own: bool,
) -> None:
    # Given: workspace and external packages share Cargo's generic custom-build target name.
    metadata = {
        "workspace_members": ["own"],
        "packages": [
            {
                "id": "own",
                "name": "kamerton-burn",
                "targets": [
                    {"name": "build-script-build", "kind": ["custom-build"]},
                    {"name": "kamerton_burn", "kind": ["lib"]},
                ],
            },
            {
                "id": "foreign",
                "name": "num-traits",
                "targets": [
                    {"name": "build-script-build", "kind": ["custom-build"]},
                ],
            },
        ],
    }
    own = {
        tmp_path / name
        for name in (
            "debug/build/kamerton-burn-a/build-script-build",
            "debug/build/kamerton-burn-a/build_script_build-a.d",
            "debug/build/kamerton-burn-b/out/source-binding.json",
            "debug/.fingerprint/kamerton-burn-a/build-script-build-script-build",
            "debug/deps/libkamerton_burn-a.rlib",
        )
    }
    foreign = {
        tmp_path / name
        for name in (
            "debug/build/num-traits-a/build-script-build",
            "debug/build/num-traits-a/build_script_build-a.d",
            "debug/build/num-traits-b/out/config.rs",
            "debug/.fingerprint/num-traits-a/build-script-build-script-build",
        )
    }
    for path in own | foreign:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"existing output")
    # When: only actual workspace outputs stand in for Cargo's equivalent package cleanup.
    selected = outputs.selected_outputs(tmp_path, metadata)
    assert set(selected) == own
    survivor = next(iter(own)) if retain_own else None
    for path in own - {survivor}:
        path.unlink()
    # Then: external cached build scripts survive lawfully, while an own survivor still refuses.
    if retain_own:
        with pytest.raises(SourceInputError, match="stale prepared"):
            outputs.require_cleanup(tmp_path, selected)
    else:
        outputs.require_cleanup(tmp_path, selected)
    assert all(path.read_bytes() == b"existing output" for path in foreign)


def test_should_cover_every_regular_debug_file_when_collection_reuse_is_observed(
    tmp_path: Path,
) -> None:
    # Given: regular files in every compiled debug-profile location, plus top-level profiles.
    paths = {
        tmp_path / "debug" / name
        for name in (
            "deps/compiled-test",
            "build/package/out/config.rs",
            ".fingerprint/package/state",
            "examples/program",
            "engine",
        )
    }
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"prepared")
    (tmp_path / "fresh.profraw").write_bytes(b"profile outside debug")
    # When: collection adds a different unit hash, or removes an existing non-artifact file.
    before = outputs.debug_profile_files(tmp_path)
    added = tmp_path / "debug/deps/different-unit-hash"
    added.write_bytes(b"new executable")
    assert outputs.debug_profile_files(tmp_path) == before | {added}
    added.unlink()
    removed = tmp_path / "debug/.fingerprint/package/state"
    removed.unlink()
    # Then: a fresh old preparation graph cannot conceal either path-census difference.
    assert before == paths
    assert outputs.debug_profile_files(tmp_path) == before - {removed}


@pytest.mark.parametrize("redirected", [False, True], ids=["missing", "symlinked"])
def test_should_refuse_debug_profile_when_missing_or_redirected(
    tmp_path: Path,
    redirected: bool,
) -> None:
    # Given: there is no regular current instrumented debug directory to census.
    if redirected:
        (tmp_path / "elsewhere").mkdir()
    # When: the current profile is missing, or is redirected outside its expected directory.
    if redirected:
        (tmp_path / "debug").symlink_to(tmp_path / "elsewhere", target_is_directory=True)
    # Then: no empty or redirected snapshot can masquerade as prepared compiler output.
    with pytest.raises(SourceInputError, match="regular directory"):
        outputs.debug_profile_files(tmp_path)
