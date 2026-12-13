"""One real tiny Cargo build verifies the shared decoder against compiler-emitted filenames."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from kamerton_build.adapters.rust_source_inputs import cargo_messages, compiler_read_paths

from tools.quality.tests.rust_inputs.rust_source_inputs_test_support import _fixture, _run


@pytest.mark.rust_toolchain
def test_should_keep_literal_source_names_when_real_rustc_emits_make_dependencies(
    tmp_path: Path,
) -> None:
    # Given: tracked source filenames whose spaces and quotes are not POSIX shell syntax.
    cargo = _fixture(tmp_path)
    names = ("escaped space.rs", 'literal"quote.rs')
    for name in names:
        (tmp_path / "src/rust/src" / name).write_text("()\n")
    main = tmp_path / "src/rust/src/main.rs"
    includes = "".join(f"let _ = include!({json.dumps(name)});" for name in names)
    main.write_text(main.read_text().replace("fn main() {", "fn main() {" + includes, 1))
    _run(tmp_path, ["git", "add", "."])
    _run(
        tmp_path,
        [
            "git",
            "-c",
            "user.name=control",
            "-c",
            "user.email=control@example.invalid",
            "commit",
            "-qm",
            "real compiler Make filename control",
        ],
    )
    metadata = json.loads(
        _run(
            tmp_path,
            [
                *cargo,
                "metadata",
                "--format-version=1",
                "--manifest-path",
                "src/rust/Cargo.toml",
                "--locked",
                "--offline",
            ],
        )
    )
    metadata["target_directory"] = str(tmp_path / "build/control")
    # When: real rustc writes dep-info for that ordinary release build, with no runtime execution.
    messages = cargo_messages(
        _run(
            tmp_path,
            [
                *cargo,
                "build",
                "--manifest-path",
                "src/rust/Cargo.toml",
                "--locked",
                "--offline",
                "--target-dir",
                "build/control",
                "--release",
                "--message-format=json",
            ],
        )
    )
    actual = compiler_read_paths(tmp_path, metadata, messages)
    # Then: the actual compiler rules preserve both filenames, not a dequoted or split substitute.
    assert {"src/rust/src/" + name for name in names}.issubset(actual)
