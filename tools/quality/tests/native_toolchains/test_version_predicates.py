"""Explicit version predicates: PEP 440 previews in range and exact opaque text only."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from kamerton_build.adapters import cpp
from kamerton_build.registry import BuildError, Registry
from kamerton_build.version_predicates import (
    extract_probe_version,
    family_predicate,
    match_probe_output,
    match_version,
    parse_predicate,
)

from tools.quality.tests.build_frontdoor.build_frontdoor_support import ROOT, repository

_USAGE = 2
_ROCM_CLANG_REV = "bdc35841c97ff51400273b91d7bc05c96e19c2d9"
_ROCM_CLANG_EXACT = f"24.0.0git (https://github.com/ROCm/llvm-project.git {_ROCM_CLANG_REV})"
_ROCM_CLANG_OTHER = (
    "24.0.0git (https://github.com/ROCm/llvm-project.git 0000000000000000000000000000000000000000)"
)
_ROCM_CLANG_DIRTY = f"{_ROCM_CLANG_EXACT}-dirty"


@pytest.mark.parametrize(
    ("predicate", "observed", "expected"),
    (
        pytest.param("==1.99.1", "1.99.1", True, id="exact-match"),
        pytest.param("==1.99.1", "1.99.10", False, id="exact-prefix-refused"),
        pytest.param("==1.99.1", "1.99.1rc1", False, id="exact-pre-refused"),
        pytest.param("==0.2.dev2", "0.2.dev2", True, id="dev-exact-match"),
        pytest.param("==0.2.dev2", "0.2.dev1", False, id="dev-exact-other-refused"),
        pytest.param("==0.2.dev2", "0.2", False, id="dev-exact-final-refused"),
        pytest.param("==26.13.0", "v26.13.0", True, id="leading-v-match"),
        pytest.param("==26.13.0", "26.13.1", False, id="patch-mismatch"),
        pytest.param("==3.14.*", "3.14.0", True, id="series-zero-patch"),
        pytest.param("==3.14.*", "3.14.10", True, id="series-patch"),
        pytest.param("==3.14.*", "3.14.0rc1", True, id="series-preview-in-range"),
        pytest.param("==3.14.*", "3.14.10.dev1", True, id="series-dev-in-range"),
        pytest.param("==3.14.*", "3.14", False, id="series-missing-patch"),
        pytest.param("==3.14.*", "3.13.9", False, id="series-older-minor"),
        pytest.param("==3.14.*", "3.15.0", False, id="series-newer-minor"),
        pytest.param("==3.14.*", "3.15.0a1", False, id="series-newer-minor-alpha"),
        pytest.param("==3.14.*", "3.140.0", False, id="series-prefix-confusion"),
        pytest.param(">=157", "157.0.0", True, id="min-exact-bound"),
        pytest.param(">=157", "158.0.8127.36", True, id="min-newer-release"),
        pytest.param(">=157", "159.0rc1", True, id="min-in-range-preview"),
        pytest.param(">=157", "157.0.1rc1", True, id="min-patch-preview-in-range"),
        pytest.param(">=3.28", "4.3.0a1", True, id="min-cmake-preview-in-range"),
        pytest.param(">=157", "156.9rc1", False, id="min-below-range-preview"),
        pytest.param(">=157", "157.0rc1", False, id="min-bound-preview-refused"),
        pytest.param(">=3.28", "3.28.0rc1", False, id="min-cmake-bound-preview-refused"),
        pytest.param(">=157,<160", "157.0", True, id="bounded-lower"),
        pytest.param(">=157,<160", "159.0rc1", True, id="bounded-in-range-preview"),
        pytest.param(">=157,<160", "156.9rc1", False, id="bounded-below-preview"),
        pytest.param(">=157,<160", "157.0rc1", False, id="bounded-lower-preview-refused"),
        pytest.param(">=157,<160", "160.0rc1", False, id="bounded-upper-preview-refused"),
        pytest.param(">=157,<160", "160.0", False, id="bounded-upper-exclusive"),
        pytest.param(">=13.3,<=16.2.1", "13.3", True, id="inclusive-lower-exact"),
        pytest.param(">=13.3,<=16.2.1", "13.3.0", True, id="inclusive-lower-patch-zero"),
        pytest.param(">=13.3,<=16.2.1", "16.2.1", True, id="inclusive-upper-exact"),
        pytest.param(">=13.3,<=16.2.1", "16.2.1rc1", True, id="inclusive-upper-preview"),
        pytest.param(">=13.3,<=16.2.1", "13.2", False, id="inclusive-below-lower"),
        pytest.param(">=13.3,<=16.2.1", "13.2.9", False, id="inclusive-below-lower-patch"),
        pytest.param(">=13.3,<=16.2.1", "13.3.0rc1", False, id="inclusive-lower-preview-refused"),
        pytest.param(">=13.3,<=16.2.1", "16.2.1.1", False, id="inclusive-above-upper-micro"),
        pytest.param(">=13.3,<=16.2.1", "16.2.1.post1", False, id="inclusive-above-upper-post"),
        pytest.param(">=13.3,<=16.2.1", "16.2.2rc1", False, id="inclusive-above-upper-next-rc"),
        pytest.param(">=13.3,<=16.2.1", "16.2.2", False, id="inclusive-above-upper-patch"),
        pytest.param(">=13.3,<=16.2.1", "16.3", False, id="inclusive-above-upper-minor"),
        pytest.param(">=13.3,<=16.2.1", "13.3.0-6ubuntu2", False, id="inclusive-opaque-refused"),
        pytest.param("==24.0.0git", "24.0.0git", True, id="opaque-git-exact"),
        pytest.param("==24.0.0git", "24.0.0git9", False, id="opaque-git-suffix-refused"),
        pytest.param("==Mojo 1.2.0 (2016d0cd)", "Mojo 1.2.0 (2016d0cd)", True, id="opaque-mojo"),
        pytest.param(
            "==Mojo 1.2.0 (2016d0cd)", "Mojo 1.2.0 (deadbeef)", False, id="opaque-mojo-other-hash"
        ),
        pytest.param("==nightly-2026-08-27", "nightly-2026-08-27", True, id="opaque-nightly"),
        pytest.param(
            "==nightly-2026-08-27", "nightly-2026-08-28", False, id="opaque-nightly-other-date"
        ),
        pytest.param(">=24", "24.0.0git", False, id="opaque-git-refused-by-range"),
        pytest.param(">=1.2", "Mojo 1.2.0 (2016d0cd)", False, id="opaque-mojo-refused-by-range"),
        pytest.param("==24.0.*", "24.0.0git", False, id="opaque-git-refused-by-series"),
        pytest.param(">=2026", "nightly-2026-08-27", False, id="opaque-nightly-refused-by-range"),
    ),
)
def test_should_match_pep440_and_opaque_versions_when_predicate_is_evaluated(
    predicate: str, observed: str, expected: bool
) -> None:
    # Given: an explicit predicate and a candidate version string (including previews and opaques).
    # When: matching the version directly.
    # Then: PEP 440 bounds admit in-range previews, refuse out-of-range previews and opaque ranges.
    assert match_version(predicate, observed) is expected


@pytest.mark.parametrize(
    ("bad_predicate", "pattern"),
    (
        pytest.param("", "non-empty", id="empty"),
        pytest.param("1.99.1", "Unsupported version predicate clause", id="bare-version"),
        pytest.param("~=3.14", "Unsupported version predicate clause", id="compatible-op"),
        pytest.param(">157", "Unsupported version predicate clause", id="gt-op"),
        pytest.param("!=157", "Unsupported version predicate clause", id="ne-op"),
        pytest.param("<=16.2.*", "concrete PEP 440 version", id="lte-series-refused"),
        pytest.param(">=24.0.0git", "opaque/unparseable", id="opaque-git-min"),
        pytest.param(">=nightly-2026-08-27", "opaque/unparseable", id="opaque-nightly-min"),
        pytest.param("<Mojo 1.2.0 (2016d0cd)", "opaque/unparseable", id="opaque-mojo-max"),
        pytest.param("<=Mojo 1.2.0 (2016d0cd)", "opaque/unparseable", id="opaque-mojo-lte"),
        pytest.param("==3.*", r"major\.minor\.\*", id="single-segment-series"),
        pytest.param("==nightly.*", r"major\.minor\.\*", id="opaque-series"),
        pytest.param(">=160,<157", "strictly less", id="inverted-bounds"),
        pytest.param(">=16.3,<=13.3", "strictly less", id="inverted-inclusive-bounds"),
        pytest.param(">=16.2.1,<=16.2.1", "strictly less", id="equal-inclusive-bounds"),
        pytest.param(">=157,>=158", "Duplicate range operator", id="duplicate-min"),
        pytest.param(">=13.3,<16.3,<=16.2.1", "Duplicate range operator", id="both-upper-ops"),
        pytest.param("<=16.2.1,<=16.3", "Duplicate range operator", id="duplicate-lte"),
        pytest.param(">=157,", "Malformed version predicate", id="trailing-comma"),
    ),
)
def test_should_refuse_invalid_or_opaque_range_predicates_when_parsed(
    bad_predicate: str, pattern: str
) -> None:
    # Given: a malformed, implicit, inverted, or opaque range/series predicate.
    # When: parsing the predicate.
    # Then: parser fails closed with an actionable ValueError naming the refusal.
    with pytest.raises(ValueError, match=pattern):
        parse_predicate(bad_predicate)


def test_should_treat_embedded_star_opaque_string_as_literal_when_parsed() -> None:
    # Given: a non-wildcard opaque exact string containing a literal star character.
    # When: parsing and matching it against another string.
    parsed = parse_predicate("==24.0.*git")
    # Then: it stays a literal opaque exact target and never behaves like a glob wildcard.
    assert parsed.opaque_exact == "24.0.*git"
    assert match_version(parsed, "24.0.*git") is True
    assert match_version(parsed, "24.0.1git") is False


@pytest.mark.parametrize(
    ("predicate", "stdout", "expected_match", "expected_label"),
    (
        pytest.param(
            ">=157",
            "Chromium 158.0.8127.36 Fedora Project",
            True,
            "158.0.8127.36",
            id="chromium-release",
        ),
        pytest.param(">=157", "Chromium 159.0rc1", True, "159.0rc1", id="chromium-in-range-rc"),
        pytest.param(">=157", "Chromium 157.0rc1", False, "157.0rc1", id="chromium-bound-rc"),
        pytest.param(">=157", "Chromium 156.9rc1", False, "156.9rc1", id="chromium-below-rc"),
        pytest.param(
            "==0.2.dev2",
            "mblack, 0.2.dev2 (compiled: no)\nPython (CPython) 3.12.16",
            True,
            "0.2.dev2",
            id="mblack-dev-line1",
        ),
        pytest.param(
            ">=1.27",
            "rustup 1.29.3 (edbc831ce 2026-11-02)\ninfo: active rustc 1.99.1",
            True,
            "1.29.3",
            id="rustup-line1",
        ),
        pytest.param(
            "==16.2.1",
            "cc (GCC) 16.2.1 20261029 (Red Hat 16.2.1-3)\nCopyright (C) 2026",
            True,
            "16.2.1",
            id="gcc-cc",
        ),
        pytest.param(
            "==22.1.8",
            "LLVM (http://llvm.org/):\n  LLVM version 22.1.8\n  Optimized build.",
            True,
            "22.1.8",
            id="llvm-multiline",
        ),
        pytest.param(
            "==22.1.8",
            "clang-format version 22.1.8 (Fedora 22.1.8-4.fc44)",
            True,
            "22.1.8",
            id="clang-format",
        ),
        pytest.param(
            "==" + _ROCM_CLANG_EXACT,
            f"AMD clang version {_ROCM_CLANG_EXACT}\nTarget: x86_64-unknown-linux-gnu",
            True,
            _ROCM_CLANG_EXACT,
            id="rocm-clang-exact-revision",
        ),
        pytest.param(
            "==" + _ROCM_CLANG_EXACT,
            f"AMD clang version {_ROCM_CLANG_OTHER}",
            False,
            _ROCM_CLANG_OTHER,
            id="rocm-clang-different-revision-refused",
        ),
        pytest.param(
            "==" + _ROCM_CLANG_EXACT,
            f"AMD clang version {_ROCM_CLANG_DIRTY}\nTarget: x86_64-unknown-linux-gnu",
            False,
            _ROCM_CLANG_DIRTY,
            id="rocm-clang-suffixed-revision-refused",
        ),
        pytest.param(
            "==" + _ROCM_CLANG_EXACT,
            "AMD clang version 24.0.0git",
            False,
            "24.0.0git",
            id="rocm-clang-shared-prefix-only-refused",
        ),
        pytest.param(
            "==24.0.0git",
            "AMD LLVM version 24.0.0git\n  Optimized build.",
            True,
            "24.0.0git",
            id="rocm-clang-tidy-real-banner",
        ),
        pytest.param(
            "==24.0.0git",
            "LLVM version 24.0.0git-custom",
            False,
            "24.0.0git-custom",
            id="opaque-suffixed-mismatch-refused",
        ),
        pytest.param(
            "==24.0.0git",
            "AMD LLVM version 24.0.0git (custom)\n  Optimized build.",
            False,
            "24.0.0git (custom)",
            id="opaque-trailing-field-refused",
        ),
        pytest.param(
            "==22.1.8",
            "LLVM version 22.1.8-custom",
            False,
            "22.1.8-custom",
            id="pep440-suffixed-custom-refused",
        ),
        pytest.param(
            ">=157",
            "chromium-browser 157\nBuilt with library 1.2.3",
            True,
            "157",
            id="line1-integer-beats-line2-dotted",
        ),
        pytest.param(
            ">=157",
            "chromium-browser 156\nBuilt with library 200.0.0",
            False,
            "156",
            id="line1-older-integer-not-masked-by-line2-dotted",
        ),
        pytest.param(
            ">=17",
            "openjdk 25 2026-10-20\nOpenJDK Runtime Environment 25.0.0",
            True,
            "25",
            id="line1-integer-with-date",
        ),
        pytest.param(
            ">=17",
            "openjdk 25.0.5 2026-10-20\nOpenJDK Runtime Environment",
            True,
            "25.0.5",
            id="openjdk",
        ),
        pytest.param("==26.13.0", "v26.13.0", True, "26.13.0", id="node-v-prefix"),
        pytest.param(">=9", "11.20.0", True, "11.20.0", id="npm"),
        pytest.param(">=1.11", "1.13.2", True, "1.13.2", id="ninja"),
        pytest.param(">=2.25", "git version 2.56.0", True, "2.56.0", id="git"),
        pytest.param(">=4.3", "GNU Make 4.4.1\nBuilt for x86_64", True, "4.4.1", id="gnu-make"),
        pytest.param(
            ">=4.3",
            "wrapper notice: no version here\n"
            "Copyright (C) 1988-2023 Free Software Foundation, Inc.",
            False,
            "wrapper notice: no version here",
            id="gnu-copyright-line2-not-parsed-as-tagged-version",
        ),
        pytest.param(
            ">=4.3",
            "Copyright (C) 1988-2023 Free Software Foundation, Inc.\nGNU Make 3.8",
            False,
            "3.8",
            id="gnu-copyright-line1-does-not-mask-make-version-line2",
        ),
        pytest.param(
            ">=4.3",
            "Copyright (C) 1988-2023 Free Software Foundation, Inc.",
            False,
            "Copyright (C) 1988-2023 Free Software Foundation, Inc.",
            id="gnu-copyright-only-banner-refused",
        ),
        pytest.param("==3.14.*", "Python 3.14.10", True, "3.14.10", id="cpython"),
        pytest.param(
            "==1.2.0 (2016d0cd)",
            "Mojo 1.2.0 (2016d0cd)",
            True,
            "1.2.0 (2016d0cd)",
            id="mojo-exact-build",
        ),
        pytest.param(
            "==1.2.0 (2016d0cd)",
            "Mojo 1.2.0 (deadbeef)",
            False,
            "1.2.0 (deadbeef)",
            id="mojo-other-build-refused",
        ),
        pytest.param(
            "==1.2.0 (2016d0cd)",
            "Mojo 1.2.0 (2016d0cd)-custom",
            False,
            "1.2.0 (2016d0cd)-custom",
            id="mojo-suffixed-build-refused",
        ),
    ),
)
def test_should_extract_and_match_cli_outputs_when_tool_probes_run(
    predicate: str, stdout: str, expected_match: bool, expected_label: str
) -> None:
    # Given: realistic CLI --version output for each host toolchain.
    # When: matching the probe output against its explicit predicate.
    matched, label = match_probe_output(predicate, stdout)
    # Then: both match verdict and extracted observed version label are exact.
    assert matched is expected_match
    assert label == expected_label


def test_should_synthesize_family_predicates_when_native_pin_formats_are_converted() -> None:
    # Given: native pin formats from spec/quality-gates.json.
    # When: deriving explicit family predicates and parsing single-integer probes.
    # Then: cmake uses >=, python uses ==X.Y.*, exact compilers use ==, integer probes parse.
    assert family_predicate("cmake", "cpp", "3.28") == ">=3.28"
    assert family_predicate("text", "python", "3.14") == "==3.14.*"
    assert family_predicate("rust", "rust", "1.99.1") == "==1.99.1"
    assert family_predicate("dotnet", "dotnet", "11.0.100") == "==11.0.100"
    assert family_predicate("julia", "julia", "1.13.3") == "==1.13.3"
    assert family_predicate("mojo", "mojo", "1.2.0 (2016d0cd)") == "==1.2.0 (2016d0cd)"
    assert extract_probe_version("chromium-browser 157") == "157"
    assert extract_probe_version("nightly-2026-08-27") is None


def test_should_enforce_approved_requirements_and_reasons_when_registry_loads(
    tmp_path: Path,
) -> None:
    # Given: the live spec/quality-gates.json frontdoor family requirements and planted defects.
    registry = Registry.load(ROOT)
    families = registry.configuration["families"]
    repository(tmp_path)
    gates_path = tmp_path / "spec/quality-gates.json"
    # When: inspecting live requirements and loading planted invalid predicates and reasons.
    bad_opaque = json.loads(gates_path.read_text(encoding="utf-8"))
    bad_opaque["frontdoor"]["families"]["cpp"]["tool_versions"][cpp.DEFAULT_ROCM_CLANG_TIDY] = (
        ">=24.0.0git"
    )
    gates_path.write_text(json.dumps(bad_opaque), encoding="utf-8")
    with pytest.raises(BuildError, match="field tool_versions") as caught:
        Registry.load(tmp_path)

    repository(tmp_path)
    bad_reason = json.loads(gates_path.read_text(encoding="utf-8"))
    bad_reason["frontdoor"]["families"]["rust"]["tool_version_reasons"]["not-a-tool"] = "invented"
    gates_path.write_text(json.dumps(bad_reason), encoding="utf-8")
    with pytest.raises(BuildError, match="field tool_version_reasons") as caught_reason:
        Registry.load(tmp_path)

    # Then: live predicates and reasons match approved policy and planted defects fail with exit 2.
    assert caught.value.code == _USAGE
    assert caught_reason.value.code == _USAGE
    assert families["rust"]["tool_versions"]["chromium-browser"] == ">=157"
    assert families["rust"]["tool_versions"]["node"] == "==26.14.0"
    assert families["rust"]["tool_version_reasons"]["node"] == "exact until tested"
    assert families["python"]["tool_versions"]["node"] == "==26.14.0"
    assert families["python"]["tool_version_reasons"]["node"] == "exact until tested"
    assert families["mojo"]["tool_versions"]["mblack"] == "==0.2.dev2"
    rocm_clang = str(cpp.DEFAULT_ROCM_ROOT / "lib/llvm/bin/clang++")
    assert _ROCM_CLANG_REV in families["cpp"]["tool_versions"][rocm_clang]
    assert families["cpp"]["tool_versions"]["clang-format"] == "==23.1.6"
