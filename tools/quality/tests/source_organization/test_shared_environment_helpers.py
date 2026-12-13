"""Shared process-environment, source-path, and notice helpers stay single-sourced."""

from __future__ import annotations

import stat
from pathlib import Path

import pytest
from kamerton_build import gpu_authority, process_environment
from kamerton_quality import command_supervisor
from kamerton_quality.checker_controls import integrity_findings
from kamerton_quality.coverage_cpp import coverage_cpp_environment
from kamerton_quality.coverage_rust import coverage_rust_environment
from kamerton_quality.csharp.audit import csharp_source_paths
from kamerton_quality.source_audit.source_audit import python_source_paths
from kamerton_quality.source_audit.source_audit_julia import julia_source_paths
from kamerton_quality.source_audit.source_audit_rust import rust_source_paths
from kamerton_quality.source_audit.source_exceptions import regular_source_paths


def test_should_resolve_executables_and_raise_caller_error_type_when_candidates_vary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a real executable, a symlink pointing to it, a non-executable file, and a folder.
    tool = tmp_path / "tool"
    tool.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    tool.chmod(stat.S_IRWXU)
    link = tmp_path / "tool-link"
    link.symlink_to(tool)
    plain = tmp_path / "plain"
    plain.write_text("data\n", encoding="utf-8")
    plain.chmod(stat.S_IRUSR | stat.S_IWUSR)
    folder = tmp_path / "folder"
    folder.mkdir()
    monkeypatch.chdir(tmp_path)

    # When: valid absolute files and symlinks resolve through the shared helper and wrappers.
    resolved = tool.resolve(strict=True)
    direct = process_environment.resolved_executable(tool.as_posix(), "tool", ValueError)
    linked = process_environment.resolved_executable(link.as_posix(), "tool", ValueError)
    cpp_resolved = coverage_cpp_environment._resolved_executable(tool.as_posix(), "cc")
    rust_resolved = coverage_rust_environment._resolved_executable(tool.as_posix(), "ld")

    # Then: valid candidates match the canonical target and invalid ones raise caller errors.
    assert direct == resolved
    assert linked == resolved
    assert cpp_resolved == resolved
    assert rust_resolved == resolved
    with pytest.raises(coverage_cpp_environment.CppEnvironmentError, match="absent from runner"):
        coverage_cpp_environment._resolved_executable(None, "cmake")
    with pytest.raises(coverage_rust_environment.RustEnvironmentError, match="cannot be resolved"):
        coverage_rust_environment._resolved_executable((tmp_path / "missing").as_posix(), "ld")
    for invalid in ("tool", plain.as_posix(), folder.as_posix()):
        with pytest.raises(ValueError, match="not an absolute executable"):
            process_environment.resolved_executable(invalid, "tool", ValueError)


def test_should_derive_hidden_devices_and_supervisor_constants_when_modules_load() -> None:
    # Given: single-sourced visibility and supervisor constants in kamerton_build.
    expected = dict.fromkeys(process_environment.DEVICE_VISIBILITY_VARIABLES, "")
    # When: GPU authority and command supervisor expose their shared constants.
    hidden = gpu_authority.HIDDEN_DEVICES
    bootstrap = command_supervisor.BOOTSTRAP
    parent_env = command_supervisor._PARENT_PID_ENV
    # Then: hidden devices and supervisor bootstrap aliases stay identical to the single source.
    assert hidden == expected
    assert bootstrap is process_environment.SUPERVISOR_BOOTSTRAP
    assert parent_env is process_environment.SUPERVISOR_PARENT_PID_ENV


def test_should_collect_sorted_regular_non_symlink_sources_when_roots_contain_mixed_entries(
    tmp_path: Path,
) -> None:
    # Given: a source tree containing regular files, a matching symlink, a directory, and noise.
    root = tmp_path / "tree"
    nested = root / "nested"
    nested.mkdir(parents=True)
    first_cs = root / "Alpha.cs"
    second_cs = nested / "Beta.cs"
    first_rs = root / "lib.rs"
    first_py = nested / "mod.py"
    first_jl = root / "Unit.jl"
    other = root / "notes.txt"
    for path in (first_cs, second_cs, first_rs, first_py, first_jl, other):
        path.write_text("", encoding="utf-8")
    (root / "Linked.cs").symlink_to(first_cs)
    (root / "Linked.rs").symlink_to(first_rs)
    (root / "Linked.py").symlink_to(first_py)
    (root / "Linked.jl").symlink_to(first_jl)
    (root / "Dir.cs").mkdir()
    missing = tmp_path / "absent"

    # When: shared and language-specific source path collectors traverse the roots.
    collected_cs = regular_source_paths((root, root, missing), "*.cs")
    collected_rs = regular_source_paths((root, missing), "*.rs")
    collected_py = regular_source_paths((root, root, missing), "*.py")
    collected_jl = regular_source_paths((root, root, missing), "*.jl")

    # Then: duplicates, symlinks, directories, missing roots, and other suffixes are excluded.
    assert collected_cs == (first_cs, second_cs)
    assert csharp_source_paths((root, missing)) == collected_cs
    assert collected_rs == (first_rs,)
    assert rust_source_paths((root, missing)) == collected_rs
    assert collected_py == (first_py,)
    assert python_source_paths((root, missing)) == collected_py
    assert collected_jl == (first_jl,)
    assert julia_source_paths((root, missing)) == collected_jl


def test_should_render_changed_language_notices_when_admitted_markers_appear(
    tmp_path: Path,
) -> None:
    # Given: changed C#, Rust, and C++ files with admitted notices and one non-matching file.
    cs_file = tmp_path / "src/dotnet/Sample.cs"
    rs_file = tmp_path / "src/rust/sample/src/lib.rs"
    cpp_file = tmp_path / "src/cpp/test/sample_test.cpp"
    for path in (cs_file, rs_file, cpp_file):
        path.parent.mkdir(parents=True, exist_ok=True)
    cs_file.write_text(
        '[SuppressMessage("CodeQuality", "IDE0051", Justification = "fixture reason")]\n'
        "internal sealed class Sample {}\n",
        encoding="utf-8",
    )
    rs_file.write_text(
        '#[expect(dead_code, reason = "fixture reason")]\nfn helper() {}\n',
        encoding="utf-8",
    )
    cpp_file.write_text(
        "// Tolerance: 1e-6 fixture bound\n"
        "void sample(int slot) {}  // NOLINT(misc-unused-parameters): fixture reason\n",
        encoding="utf-8",
    )
    changed = (
        "src/dotnet/Sample.cs",
        "src/rust/sample/src/lib.rs",
        "src/cpp/test/sample_test.cpp",
        "README.md",
    )

    # When: each notice function inspects the changed paths and when no files match.
    tolerances = integrity_findings.tolerance_annotation_notices(tmp_path, changed)
    csharp = integrity_findings.csharp_suppression_notices(tmp_path, changed)
    rust = integrity_findings.rust_suppression_notices(tmp_path, changed)
    cpp = integrity_findings.cpp_suppression_notices(tmp_path, changed)

    # Then: every notice carries its exact rule prefix and empty inputs return empty tuples.
    assert len(tolerances) == 1
    assert tolerances[0].startswith("TEST_TOLERANCE_ANNOTATION: src/cpp/test/sample_test.cpp:")
    assert len(csharp) == 1
    assert csharp[0].startswith("CSHARP_ADMITTED_SUPPRESSION: src/dotnet/Sample.cs:")
    assert len(rust) == 1
    assert rust[0].startswith("RUST_ADMITTED_SUPPRESSION: src/rust/sample/src/lib.rs:")
    assert len(cpp) == 1
    assert cpp[0].startswith("CPP_ADMITTED_SUPPRESSION: src/cpp/test/sample_test.cpp:")
    assert integrity_findings.tolerance_annotation_notices(tmp_path, ("README.md",)) == ()
    assert integrity_findings.csharp_suppression_notices(tmp_path, ("README.md",)) == ()
    assert integrity_findings.rust_suppression_notices(tmp_path, ("README.md",)) == ()
    assert integrity_findings.cpp_suppression_notices(tmp_path, ("README.md",)) == ()
