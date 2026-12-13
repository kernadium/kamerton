"""Fail-closed engine design-reason registry controls under the we_own_the_maths rule."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from kamerton_benchmark.fair_comparison.design_reasons import (
    DESIGN_REASONS_PATH,
    OWNERSHIP_RULE,
    design_reason_from_mapping,
    load_engine_design_reasons,
)
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    require_array,
    require_object,
    require_string,
)

_ROOT = Path(__file__).resolve().parents[4]


def _copy_registries(tmp_path: Path) -> Path:
    for relative in (Path("spec/engines.json"), DESIGN_REASONS_PATH):
        destination = tmp_path / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(_ROOT / relative, destination)
    return tmp_path


def verify_design_reason_sources(root: Path) -> dict[str, JsonObject]:
    """Verify every registered engine cites existing non-symlink source files under root."""
    engines_doc = json.loads((root / "spec/engines.json").read_text(encoding="utf-8"))
    registered = {row["engine_id"] for row in engines_doc["engines"]}
    raw_text = (root / DESIGN_REASONS_PATH).read_text(encoding="utf-8")
    resolved_root = root.resolve(strict=True)
    reasons = load_engine_design_reasons(root)
    assert set(reasons) == registered
    assert len(reasons) == len(registered)
    assert f'"ownership_rule": "{OWNERSHIP_RULE}"' in raw_text
    for engine_id, entry in reasons.items():
        combined_text = require_string(entry["backward_reason"], f"{engine_id} backward_reason")
        for raw_feature in require_array(
            entry["unused_framework_features"], f"{engine_id} unused_framework_features"
        ):
            feature = require_object(raw_feature, f"{engine_id} feature")
            combined_text += " " + require_string(feature["reason"], f"{engine_id} feature reason")
        source_files = require_array(entry["source_files"], f"{engine_id} source_files")
        assert source_files
        for raw_file in source_files:
            path_text = require_string(raw_file, f"{engine_id} source_files entry")
            candidate = root / path_text
            assert candidate.is_file() and not candidate.is_symlink(), (
                f"{engine_id} cites missing or symlinked file {path_text!r}"
            )
            assert resolved_root in candidate.resolve(strict=True).parents
            assert path_text in combined_text, f"{engine_id} omits citation for {path_text}"
    return reasons


def test_should_cover_every_registered_engine_and_cite_existing_files_when_loading_registry() -> (
    None
):
    # Given: the live spec/engines.json and benchmarks/engine-design-reasons.json files.
    # When: loading the registry and checking every cited source file against the live checkout.
    reasons = verify_design_reason_sources(_ROOT)

    # Then: every engine cites existing source files and declares its active backward mode.
    assert design_reason_from_mapping(reasons, "rust_burn")["backward_mode"] == "framework_autodiff"
    assert (
        design_reason_from_mapping(reasons, "python_jax")["backward_mode"] == "framework_autodiff"
    )
    assert (
        design_reason_from_mapping(reasons, "python_iree")["backward_mode"] == "framework_autodiff"
    )
    jax_reason = require_string(
        design_reason_from_mapping(reasons, "python_jax")["backward_reason"], "jax reason"
    )
    assert "configuration_id='jax_grad'" in jax_reason and "jax.grad" in jax_reason
    assert "operator-local BF16 matrix accumulation boundaries" in jax_reason


def test_should_refuse_missing_source_file_when_verifying_design_reason_sources(
    tmp_path: Path,
) -> None:
    # Given: a temporary registry copy whose cited source files exist except one planted dead path.
    root = _copy_registries(tmp_path)
    path = root / DESIGN_REASONS_PATH
    doc = json.loads(path.read_text(encoding="utf-8"))
    dead_path = "src/python/jax/src/kamerton_jax/engine/missing_source_file.py"
    for entry in doc["engines"]:
        for relative in entry["source_files"]:
            target = root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("# stub\n", encoding="utf-8")
        if entry["engine_id"] == "python_jax":
            entry["source_files"] = sorted([*entry["source_files"], dead_path])
            entry["backward_reason"] = f"{entry['backward_reason']} ({dead_path})"
    path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")

    # When: verifying every cited source file against the temporary checkout.
    with pytest.raises(AssertionError, match=dead_path):
        verify_design_reason_sources(root)

    # Then: verification refuses the planted dead path loudly.
    assert not (root / dead_path).exists()


def _mutate_registry(doc: dict[str, object], fault: str) -> None:
    engines = doc["engines"]
    assert isinstance(engines, list)
    first = engines[0]
    assert isinstance(first, dict)
    mutators = {
        "missing-engine": engines.pop,
        "extra-engine": lambda: engines.append(
            {
                "engine_id": "zz_invented_engine",
                "backward_mode": "handwritten_backward",
                "backward_reason": "invented in src/fake/engine.py",
                "source_files": ["src/fake/engine.py"],
                "unused_framework_features": [],
            }
        ),
        "duplicate-engine": lambda: engines.append(dict(first)),
        "unsorted": engines.reverse,
        "bad-mode": lambda: first.__setitem__("backward_mode", "magic_autodiff"),
        "blank-reason": lambda: first.__setitem__("backward_reason", ""),
        "duplicate-feature": lambda: first["unused_framework_features"].append(
            dict(first["unused_framework_features"][0])
        ),
        "bad-rule": lambda: doc.__setitem__("ownership_rule", "framework_owns_the_maths"),
        "empty-sources": lambda: first.__setitem__("source_files", []),
        "unsorted-sources": first["source_files"].reverse,
    }
    mutators[fault]()


@pytest.mark.parametrize(
    ("fault", "expected_code", "expected_fragment"),
    [
        pytest.param(
            "missing-engine",
            "BENCH_FAIR_COMPARISON_REASONS",
            "missing=['rust_optimized']",
            id="missing-registered-engine",
        ),
        pytest.param(
            "extra-engine",
            "BENCH_FAIR_COMPARISON_REASONS",
            "extra=['zz_invented_engine']",
            id="unregistered-engine",
        ),
        pytest.param(
            "duplicate-engine",
            "BENCH_FAIR_COMPARISON_REASONS",
            "duplicate design reason for cpp_hip",
            id="duplicate-engine",
        ),
        pytest.param(
            "unsorted",
            "BENCH_FAIR_COMPARISON_REASONS",
            "must be sorted by engine_id",
            id="unsorted-entries",
        ),
        pytest.param(
            "bad-mode",
            "BENCH_FAIR_COMPARISON_REASONS",
            "invalid backward_mode 'magic_autodiff' for cpp_hip",
            id="invalid-backward-mode",
        ),
        pytest.param(
            "blank-reason",
            "BENCH_SCHEMA_TYPE",
            "cpp_hip backward_reason must be a nonempty string",
            id="blank-backward-reason",
        ),
        pytest.param(
            "duplicate-feature",
            "BENCH_FAIR_COMPARISON_REASONS",
            "duplicate unused framework feature 'prewritten_nn_layers_and_optimizers' for cpp_hip",
            id="duplicate-unused-feature",
        ),
        pytest.param(
            "bad-rule",
            "BENCH_FAIR_COMPARISON_REASONS",
            "ownership_rule must be 'we_own_the_maths'",
            id="wrong-ownership-rule",
        ),
        pytest.param(
            "empty-sources",
            "BENCH_FAIR_COMPARISON_REASONS",
            "source_files must name at least one file for cpp_hip",
            id="empty-source-files",
        ),
        pytest.param(
            "unsorted-sources",
            "BENCH_FAIR_COMPARISON_REASONS",
            "source_files must be sorted for cpp_hip",
            id="unsorted-source-files",
        ),
    ],
)
def test_should_fail_closed_when_engine_design_reasons_registry_is_mutated(
    tmp_path: Path, fault: str, expected_code: str, expected_fragment: str
) -> None:
    # Given: a temporary copy of spec/engines.json and benchmarks/engine-design-reasons.json.
    root = _copy_registries(tmp_path)
    path = root / DESIGN_REASONS_PATH
    doc = json.loads(path.read_text(encoding="utf-8"))
    _mutate_registry(doc, fault)
    path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")

    # When: loading the mutated registry.
    with pytest.raises(BenchmarkError) as refusal:
        load_engine_design_reasons(root)

    # Then: the loader refuses the mutated registry and names the offending field and violation.
    assert refusal.value.code == expected_code
    assert expected_fragment in str(refusal.value)


def test_should_refuse_unknown_engine_id_when_looking_up_preloaded_design_reasons() -> None:
    # Given: the validated design-reasons registry mapping.
    reasons = load_engine_design_reasons(_ROOT)

    # When: looking up an unregistered engine identifier.
    with pytest.raises(BenchmarkError) as refusal:
        design_reason_from_mapping(reasons, "unknown_engine")

    # Then: lookup fails closed naming the unknown engine identifier.
    assert refusal.value.code == "BENCH_FAIR_COMPARISON_REASONS"
    assert "no design reason registered for unknown_engine" in str(refusal.value)
