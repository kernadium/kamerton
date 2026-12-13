"""A native producer is selected only through a verified receipt (synthetic receipts only)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from kamerton_benchmark.compiler_inputs.rust import (
    CompilerInputContext,
    NativeProducer,
    retain_compiler_receipt,
    verified_native_producer,
)
from kamerton_benchmark.jsonio import BenchmarkError, JsonValue
from kamerton_benchmark.runtime import source_binding

from compiler_inputs.rust_compiler_inputs_support import (
    DEP_INFO,
    ENGINE,
    LAYOUT,
    PROGRAM,
    RECEIPT,
    git,
    synthetic_repository,
    write_receipt,
)


@pytest.fixture
def compiler_repository(tmp_path: Path) -> tuple[Path, dict[str, Any]]:
    root = tmp_path / "source"
    return root, synthetic_repository(root, "sha1")


def _native_argv(root: Path) -> JsonValue:
    registry = json.loads((root / "spec/quality-gates.json").read_text())
    command: JsonValue = registry["components"][0]["gates"]["build"][0]
    return command


def test_should_select_the_receipt_named_recipe_when_the_native_build_verifies(
    compiler_repository: tuple[Path, dict[str, Any]],
) -> None:
    # Given: test-only native compiler proof for build index 0 beside a registered WASM recipe.
    root, _ = compiler_repository
    # When: capture selects the producer of the measured executable.
    producer = verified_native_producer(root, ENGINE, CompilerInputContext())
    # Then: the source-owned index and its exact registered command are selected, never WASM.
    assert producer == NativeProducer(0, _native_argv(root))


@pytest.mark.parametrize(
    "fault",
    [
        pytest.param("absent", id="absent-receipt"),
        pytest.param("engine", id="foreign-engine"),
        pytest.param("argv", id="changed-recipe"),
        pytest.param("index", id="other-build-index"),
        pytest.param("source", id="changed-compiler-input"),
        pytest.param("dep-info", id="stale-compiler-rules"),
    ],
)
def test_should_refuse_the_producer_when_its_receipt_is_absent_foreign_or_tampered(
    compiler_repository: tuple[Path, dict[str, Any]], fault: str
) -> None:
    # Given: valid test-only proof, then one crossed receipt field, source file or compiler unit.
    root, receipt = compiler_repository
    if fault == "engine":
        receipt["engine_id"] = "rust_optimized"
    elif fault == "argv":
        receipt["argv"] = [*receipt["argv"], "--features", "foreign"]
    elif fault == "index":
        receipt["build_index"] = 1
    write_receipt(root, receipt)
    if fault == "absent":
        (root / RECEIPT).unlink()
    elif fault == "source":
        (root / PROGRAM).write_text("// changed after the receipt was written\n")
    elif fault == "dep-info":
        (root / DEP_INFO).write_text("stale: absent.rs\n")
    # When: capture asks for the producer.
    with pytest.raises(BenchmarkError) as caught:
        verified_native_producer(root, ENGINE, CompilerInputContext())
    # Then: no producer is selected, so no narrower optimization scope can be claimed.
    assert caught.value.code == "BENCH_MEAS_BUILD"


def test_should_select_no_producer_when_the_engine_declares_no_compiler_receipt(
    compiler_repository: tuple[Path, dict[str, Any]],
) -> None:
    # Given: an engine whose source-owned layout lists explicit paths instead of compiler proof.
    root, _ = compiler_repository
    layout = json.loads((root / LAYOUT).read_text())
    declaration = layout["consumed_inputs"][ENGINE]
    layout["consumed_inputs"][ENGINE] = {
        "paths": [PROGRAM],
        "versions_path": declaration["versions_path"],
        "version_keys": declaration["version_keys"],
    }
    (root / LAYOUT).write_text(json.dumps(layout))
    # When: capture asks for the producer.
    producer = verified_native_producer(root, ENGINE, CompilerInputContext())
    # Then: none is selected, so every registered build command stays attested as before.
    assert producer is None


def test_should_select_the_same_producer_when_only_git_and_the_retained_receipt_remain(
    compiler_repository: tuple[Path, dict[str, Any]], tmp_path: Path
) -> None:
    # Given: a captured source binding with its receipt retained as an authenticated payload.
    root, _ = compiler_repository
    binding = source_binding.capture_source_binding(root, ENGINE)
    references: list[JsonValue] = []
    retain_compiler_receipt(root, ENGINE, references)
    binding["runtime_inputs"] = references
    retained = tmp_path / "retained"
    (retained / RECEIPT).parent.mkdir(parents=True)
    (retained / RECEIPT).write_bytes((root / RECEIPT).read_bytes())
    expected = verified_native_producer(root, ENGINE, CompilerInputContext())
    # When: the checkout advances and the build outputs disappear before replay.
    (root / PROGRAM).write_text("// later committed source\n")
    git(root, "add", PROGRAM)
    git(root, "commit", "-m", "later fixture source")
    (root / RECEIPT).unlink()
    (root / DEP_INFO).unlink()
    context = CompilerInputContext(
        source_tree=str(binding["source_tree"]), evidence=(retained, binding)
    )
    replayed = verified_native_producer(root, ENGINE, context)
    with (retained / RECEIPT).open("ab") as output:
        output.write(b" ")
    # Then: the original tree and retained receipt give the same producer; tampering refuses.
    assert replayed == expected
    with pytest.raises(BenchmarkError) as caught:
        verified_native_producer(root, ENGINE, context)
    assert caught.value.code == "BENCH_MEAS_BUILD"
