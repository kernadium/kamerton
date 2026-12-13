"""One tiny real Cargo build proves compiler receipt, embedded source and benchmark equality."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from kamerton_benchmark.runtime import source_binding
from kamerton_build.adapters.rust_source_inputs import cargo_messages, compiler_input_paths
from kamerton_smoke.rust_source_inputs import verify_compiler_receipt

from tools.quality.tests.rust_inputs.rust_source_inputs_test_support import (
    _bound_build,
    _bound_test_fixture,
    _run,
)


@pytest.mark.rust_toolchain
def test_should_match_native_build_data_when_benchmark_consumed_inputs_are_composed(
    tmp_path: Path,
) -> None:
    # Given: a tiny real workspace using the production source-embedding build helper.
    _bound_test_fixture(tmp_path)
    registry_path = tmp_path / "spec/quality-gates.json"
    registry = json.loads(registry_path.read_bytes())
    row = registry["components"][0]
    row["path"] = "src/rust"
    command = row["gates"]["test"][0].copy()
    command[command.index("test")] = "build"
    command.remove("--all-targets")
    command.append("--release")
    row["gates"]["build"] = [command]
    registry_path.write_text(json.dumps(registry))
    layout_path = tmp_path / "spec/rust-package-layout.json"
    layout = json.loads(layout_path.read_bytes())
    receipt_path = "build/rust-source/rust_educational/build-0-compiler-inputs.json"
    layout["consumed_inputs"]["rust_educational"].update(
        {
            "compiler_inputs": receipt_path,
            "build_index": 0,
        }
    )
    layout["configured_inputs"] = {"rust_educational": [{"argv": command}]}
    layout_path.write_text(json.dumps(layout))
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
            "configured shipping receipt control",
        ],
    )
    # When: the ordinary source-bound builder discovers, embeds and builds that exact recipe.
    assert _bound_build(tmp_path, gate="build") == 0
    receipt = json.loads((tmp_path / receipt_path).read_bytes())
    attempt = next((tmp_path / "build/rust-source/rust_educational").glob("build-0-*/"))
    metadata = json.loads((attempt / "metadata.json").read_bytes())
    messages = cargo_messages((attempt / "compile.jsonl").read_bytes())
    expected = compiler_input_paths(tmp_path, metadata, messages)
    embedded = json.loads(
        _run(
            tmp_path,
            [
                str(tmp_path / "build/control/x86_64-unknown-linux-gnu/release/closure-control"),
            ],
        )
    )
    observed = source_binding.capture_source_binding(tmp_path, "rust_educational")
    # Then: actual compiler/build-script/proc-macro inputs equal both independent projections.
    assert verify_compiler_receipt(tmp_path, receipt) == expected
    assert observed == embedded
    assert observed["source_input_paths"] == list(expected)
    assert {"src/rust/assets/program.txt", "src/rust/macros/src/lib.rs"}.issubset(expected)
    assert receipt["argv"] == command and receipt["build_index"] == 0
