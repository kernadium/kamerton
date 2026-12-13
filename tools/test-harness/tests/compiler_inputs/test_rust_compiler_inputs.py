"""Native-recipe and retained-proof controls; synthetic receipts never claim a real build."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pytest
from kamerton_benchmark.compiler_inputs.rust import retain_compiler_receipt
from kamerton_benchmark.jsonio import BenchmarkError, JsonValue, require_array, require_object
from kamerton_benchmark.runtime import source_binding

from compiler_inputs.rust_compiler_inputs_support import (
    DEP_INFO,
    ENGINE,
    PROGRAM,
    RECEIPT,
    git,
    rebind_synthetic_receipt,
    synthetic_repository,
    write_receipt,
)


@pytest.fixture(
    params=[pytest.param("sha1", id="git-sha1"), pytest.param("sha256", id="git-sha256")]
)
def compiler_repository(
    tmp_path: Path, request: pytest.FixtureRequest
) -> tuple[Path, dict[str, Any]]:
    root = tmp_path / "source"
    return root, synthetic_repository(root, request.param)


def test_should_bind_native_compiler_inputs_when_the_shipping_recipe_has_observed_proof(
    compiler_repository: tuple[Path, dict[str, Any]],
) -> None:
    # Given: explicit synthetic native proof and a distinct registered WASM recipe.
    root, receipt = compiler_repository
    # When: ordinary benchmark capture resolves the source-owned native build declaration.
    binding = source_binding.capture_source_binding(root, ENGINE)
    # Then: exact compiler/build inputs replace a folder union, with no inferred public commit.
    assert binding["source_input_paths"] == sorted(receipt["files"])
    assert binding["source_tree"] == receipt["source_tree"]
    assert binding["source_commit"] is None
    assert "src/rust/unused.rs" not in require_array(binding["source_input_paths"], "fixture paths")


@pytest.mark.parametrize(
    "foreign_engine_input", [False, True], ids=["own-engine-only", "foreign-engine-input"]
)
def test_should_authenticate_actual_builder_inputs_when_foreign_engine_source_is_present(
    compiler_repository: tuple[Path, dict[str, Any]], foreign_engine_input: bool
) -> None:
    # Given: explicitly synthetic compiler proof augmented with the observed builder imports.
    root, receipt = compiler_repository
    leaves = (
        "coverage_core/coverage_artifacts.py",
        "coverage_execution/coverage_command_policy.py",
        "coverage_dotnet/coverage_dotnet.py",
        "coverage_dotnet/coverage_dotnet_build.py",
        "coverage_dotnet/coverage_dotnet_build_inputs.py",
        "coverage_dotnet/coverage_dotnet_model.py",
        "coverage_core/coverage_gate.py",
        "coverage_core/coverage_source.py",
        "gate_execution.py",
    )
    paths = ["tools/quality/src/kamerton_quality/" + leaf for leaf in leaves]
    if foreign_engine_input:
        paths.append("src/python/triton/foreign_engine.py")
    for path in paths:
        candidate = root / path
        candidate.parent.mkdir(parents=True, exist_ok=True)
        candidate.write_text("# TEST_ONLY recorded builder-input identity, not a native build\n")
        receipt["files"][path] = None
    receipt["build_inputs"] = sorted([*receipt["build_inputs"], *paths])
    git(root, "add", ".")
    git(root, "commit", "-m", "synthetic actual builder-input source closure")
    rebind_synthetic_receipt(root, receipt)
    # When: the production reader validates native recipe, dep-info, Git tree and file identities.
    if foreign_engine_input:
        with pytest.raises(BenchmarkError) as caught:
            source_binding.capture_source_binding(root, ENGINE)
        # Then: a compiler-proof field cannot relabel foreign engine code as shared builder input.
        assert caught.value.code == "BENCH_ENGINE_SOURCE"
        assert "contradicts its declared owner" in str(caught.value.__cause__)
    else:
        binding = source_binding.capture_source_binding(root, ENGINE)
        # Every genuine builder path survives, and the exact complete source tree is bound.
        assert set(paths).issubset(require_array(binding["source_input_paths"], "actual paths"))
        assert binding["source_input_paths"] == sorted(receipt["files"])
        assert binding["source_tree"] == receipt["source_tree"]


def test_should_admit_regular_inputs_when_checkout_parent_is_a_symlink(
    compiler_repository: tuple[Path, dict[str, Any]],
    tmp_path: Path,
) -> None:
    # Given: a regular checkout reached through a symlink outside the source tree.
    root, _ = compiler_repository
    parent = tmp_path / "linked-parent"
    parent.symlink_to(root.parent, target_is_directory=True)
    aliased = parent / root.name
    expected = source_binding.capture_source_binding(root, ENGINE)
    # When: ordinary capture reads compiler proof and source using the aliased parent.
    observed = source_binding.capture_source_binding(aliased, ENGINE)
    # Then: parent normalization preserves the exact native projection rather than refusing it.
    assert observed == expected
    assert aliased != aliased.resolve(strict=True)


def test_should_refuse_symlinked_depinfo_when_checkout_parent_is_a_symlink(
    compiler_repository: tuple[Path, dict[str, Any]],
    tmp_path: Path,
) -> None:
    # Given: an admitted parent alias, but a symlink replaces a dep-info file inside the tree.
    root, _ = compiler_repository
    parent = tmp_path / "linked-parent"
    parent.symlink_to(root.parent, target_is_directory=True)
    dependency = root / DEP_INFO
    target = dependency.with_name("original-engine.d")
    dependency.rename(target)
    dependency.symlink_to(target)
    # When: ordinary capture follows that compiler unit through the permitted parent alias.
    with pytest.raises(BenchmarkError) as caught:
        source_binding.capture_source_binding(parent / root.name, ENGINE)
    # Then: resolving the checkout parent does not permit an internal symlink traversal.
    assert caught.value.code == "BENCH_ENGINE_SOURCE"
    assert "not a regular unsymlinked file" in str(caught.value.__cause__)


@pytest.mark.parametrize(
    ("fault", "refusal"),
    [
        pytest.param("missing", "No such file", id="missing-native-build"),
        pytest.param("wasm", "exact registered recipe", id="wasm-is-not-native"),
        pytest.param("argv", "exact registered recipe", id="changed-features"),
        pytest.param("engine", "exact registered recipe", id="foreign-engine"),
        pytest.param("dep-info", "dep-info changed", id="stale-compiler-rules"),
        pytest.param("omitted", "file identities differ", id="omitted-compiler-input"),
        pytest.param("extra", "file identities differ", id="unconsumed-source-identity"),
        pytest.param("symlink", "receipt traverses a symlink", id="symlinked-receipt"),
        pytest.param("dirty", "input differs from its exact commit", id="uncommitted-source"),
    ],
)
def test_should_refuse_unbound_inputs_when_native_receipt_or_source_is_crossed(
    compiler_repository: tuple[Path, dict[str, Any]],
    fault: str,
    refusal: str,
) -> None:
    # Given: one source-owned native profile and explicit test-only compiler proof.
    root, receipt = compiler_repository
    admitted = source_binding.capture_source_binding(root, ENGINE)
    assert admitted["source_tree"] == receipt["source_tree"]
    # When: that proof, its exact recipe, its retained unit or its source is crossed.
    if fault == "wasm":
        receipt["build_index"] = 1
        receipt["argv"][-1] = "wasm32-unknown-unknown"
    elif fault == "argv":
        receipt["argv"].extend(["--features", "foreign"])
    elif fault == "engine":
        receipt["engine_id"] = "rust_optimized"
    elif fault == "omitted":
        receipt["files"].pop(PROGRAM)
    elif fault == "extra":
        receipt["files"]["src/rust/unused.rs"] = {"byte_count": 0, "sha256": "0" * 64}
    write_receipt(root, receipt)
    if fault == "missing":
        (root / RECEIPT).unlink()
    elif fault == "dep-info":
        (root / DEP_INFO).write_text("stale: absent.rs\n")
    elif fault == "dirty":
        (root / PROGRAM).write_text("// dirty source\n")
    elif fault == "symlink":
        target = root / "build/foreign.json"
        (root / RECEIPT).rename(target)
        (root / RECEIPT).symlink_to(target)
    # Then: no compiler invocation or ownership approximation can repair the claimed identity.
    with pytest.raises(BenchmarkError) as caught:
        source_binding.capture_source_binding(root, ENGINE)
    assert caught.value.code == "BENCH_ENGINE_SOURCE"
    assert refusal in str(caught.value.__cause__)


def test_should_replay_original_native_inputs_when_only_git_and_retained_proof_remain(
    compiler_repository: tuple[Path, dict[str, Any]],
    tmp_path: Path,
) -> None:
    # Given: native source capture with the ordinary runtime-payload proof reference.
    root, receipt = compiler_repository
    binding = source_binding.capture_source_binding(root, ENGINE)
    references: list[JsonValue] = []
    retain_compiler_receipt(root, ENGINE, references)
    binding["runtime_inputs"] = references
    retained = tmp_path / "retained"
    (retained / RECEIPT).parent.mkdir(parents=True)
    (retained / RECEIPT).write_bytes((root / RECEIPT).read_bytes())
    # When: the checkout advances and compiler outputs disappear, without relabelling history.
    (root / PROGRAM).write_text("// later committed source\n")
    git(root, "add", PROGRAM)
    git(root, "commit", "-m", "later fixture source")
    (root / RECEIPT).unlink()
    (root / DEP_INFO).unlink()
    source_binding.verify_source_binding(root, retained, ENGINE, binding)
    # Then: original source objects and proof, not current files or Cargo, establish identity.
    assert binding["source_tree"] == receipt["source_tree"]
    payload = (retained / RECEIPT).read_bytes()
    assert references == [
        {
            "path": RECEIPT,
            "byte_count": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
        }
    ]


@pytest.mark.parametrize(
    "fault",
    [
        pytest.param("bytes", id="changed-receipt-bytes"),
        pytest.param("count", id="changed-reference-count"),
        pytest.param("absent", id="absent-proof-reference"),
        pytest.param("repeat", id="repeated-proof-reference"),
    ],
)
def test_should_refuse_retained_tampering_when_compiler_proof_is_replayed(
    compiler_repository: tuple[Path, dict[str, Any]],
    fault: str,
) -> None:
    # Given: the ordinary source binding and its separately authenticated native proof payload.
    root, _ = compiler_repository
    binding = source_binding.capture_source_binding(root, ENGINE)
    references: list[JsonValue] = []
    retain_compiler_receipt(root, ENGINE, references)
    binding["runtime_inputs"] = references
    # When: retained bytes or their exact-one reference are changed.
    if fault == "bytes":
        with (root / RECEIPT).open("ab") as output:
            output.write(b" ")
    elif fault == "count":
        reference = require_object(references[0], "fixture receipt reference")
        reference["byte_count"] = len((root / RECEIPT).read_bytes()) + 1
    elif fault == "absent":
        references.clear()
    else:
        references.append(references[0])
    # Then: a self-consistent source tree alone is insufficient without original compiler proof.
    with pytest.raises(BenchmarkError) as caught:
        source_binding.verify_source_binding(root, root, ENGINE, binding)
    assert caught.value.code == "BENCH_ENGINE_SOURCE"
    expected = "differs" if fault in {"bytes", "count"} else "absent or repeated"
    assert expected in str(caught.value.__cause__)
