"""Host fail-closed contract tests for shared capability compiler-emission custody."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
from kamerton_python_shared.capability.compiler_emission import (
    capture_emitted_files,
    selected_rocm_file,
    selected_rocm_root,
)


class WhenSharedCompilerEmissionRuns:
    def should_validate_selected_rocm_root_and_file_when_inputs_vary(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a temporary ROCm deployment tree alongside malformed ROCM_PATH overrides.
        rocm_root = tmp_path / "rocm"
        version_file = rocm_root / ".info/version"
        version_file.parent.mkdir(parents=True, exist_ok=True)
        version_file.write_text("10.1.0\n", encoding="utf-8")
        absent_root = tmp_path / "rocm_absent"
        absent_root.mkdir()
        link_root = tmp_path / "rocm_link"
        linked_version = link_root / ".info/version"
        linked_version.parent.mkdir(parents=True, exist_ok=True)
        linked_version.symlink_to(version_file)
        not_a_dir = tmp_path / "plain-file"
        not_a_dir.write_text("x", encoding="utf-8")
        # When: resolving valid and invalid ROCm roots and contained metadata roles.
        monkeypatch.setenv("ROCM_PATH", str(rocm_root))
        resolved_root = selected_rocm_root()
        resolved_file = selected_rocm_file(resolved_root, ".info/version")
        # Then: valid root/file resolve cleanly and every malformed override/escape fails closed.
        assert resolved_root == rocm_root.resolve()
        assert resolved_file == version_file.resolve()
        monkeypatch.setenv("rocm_path", str(rocm_root))
        with pytest.raises(RuntimeError, match="only uppercase ROCM_PATH"):
            selected_rocm_root()
        monkeypatch.delenv("rocm_path")
        for bad_value, pattern in (
            ("", "nonempty absolute"),
            (f"{rocm_root};id", "nonempty absolute"),
            ("relative/rocm", "absolute deployment"),
            (str(not_a_dir), "not a directory"),
            (str(tmp_path / "absent-dir"), "directory is absent"),
        ):
            monkeypatch.setenv("ROCM_PATH", bad_value)
            with pytest.raises(RuntimeError, match=pattern):
                selected_rocm_root()
        for unknown_role in ("bin/other", "lib/llvm/bin/llvm-objdump"):
            with pytest.raises(ValueError, match="unknown selected ROCm file role"):
                selected_rocm_file(resolved_root, unknown_role)
        with pytest.raises(RuntimeError, match="file is absent"):
            selected_rocm_file(absent_root.resolve(), ".info/version")
        with pytest.raises(RuntimeError, match="contained regular file"):
            selected_rocm_file(link_root.resolve(), ".info/version")

    def should_enforce_stage_bounds_when_capturing_emitted_files(self, tmp_path: Path) -> None:
        # Given: a private stage with regular outputs beside empty, symlink, and oversize stages.
        stage = tmp_path / "good_stage"
        (stage / "nested").mkdir(parents=True)
        (stage / "nested/kernel.hsaco").write_bytes(b"\x7fELFcode")
        # When: snapshotting valid and invalid stage layouts under capture bounds.
        captured = capture_emitted_files(stage, 16)
        # Then: regular outputs capture with exact digests and all boundary faults fail closed.
        assert len(captured) == 1 and captured[0].name == "nested/kernel.hsaco"
        assert captured[0].sha256 == hashlib.sha256(b"\x7fELFcode").hexdigest()
        with pytest.raises(RuntimeError, match="capture byte bound"):
            capture_emitted_files(stage, 0)
        with pytest.raises(RuntimeError, match="capture byte bound"):
            capture_emitted_files(stage, 64 * 1024 * 1024 + 1)
        empty_stage = tmp_path / "empty_stage"
        empty_stage.mkdir()
        with pytest.raises(RuntimeError, match="retained no emitted files"):
            capture_emitted_files(empty_stage, 8)
        zero_file_stage = tmp_path / "zero_file"
        zero_file_stage.mkdir()
        (zero_file_stage / "empty.bin").write_bytes(b"")
        with pytest.raises(RuntimeError, match="empty or excessive file"):
            capture_emitted_files(zero_file_stage, 8)
        link_stage = tmp_path / "link_stage"
        link_stage.mkdir()
        (link_stage / "bad.bin").symlink_to(stage / "nested/kernel.hsaco")
        with pytest.raises(RuntimeError, match="symbolic link"):
            capture_emitted_files(link_stage, 8)
        many_stage = tmp_path / "many_stage"
        many_stage.mkdir()
        for ordinal in range(129):
            (many_stage / f"f{ordinal:03d}.bin").write_bytes(b"x")
        with pytest.raises(RuntimeError, match="foreign or excessive files"):
            capture_emitted_files(many_stage, 8)
