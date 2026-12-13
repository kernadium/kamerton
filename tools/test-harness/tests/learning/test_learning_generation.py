"""Offline tests for canonical Fashion-MNIST task generation and caching."""

from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonValue,
    canonical_json_bytes,
    load_json,
    require_object,
    sha256_bytes,
)
from kamerton_benchmark.learning.artifacts import compare_initial_state
from kamerton_benchmark.learning.cli import load_task
from kamerton_benchmark.learning.datasets import DatasetAdapter, SplitLoader
from kamerton_benchmark.learning.reference_task import (
    HELDOUT_ROW_STREAM_ID,
    TRAIN_ROW_STREAM_ID,
    empirical_guess_loss,
    select_nonrepeating_indices,
)
from kamerton_benchmark.learning.settings import load_learning_settings
from kamerton_benchmark.learning.task import validate_task
from kamerton_benchmark.learning.task_generation import TaskGenerationOptions, prepare_learning_task
from kamerton_benchmark.measurement.measurement_completion import validate_configuration_bytes
from kamerton_benchmark.ordinary.ordinary_requests import (
    configuration,
    inference_configuration,
)
from kamerton_canonical.random_number_generation import philox4x32_10

from learning.learning_generation_support import (
    local_execution_initial_state,
    synthetic_splits,
    write_tiny_settings,
)

_REPO_ROOT = Path(__file__).resolve().parents[4]
_EXPECTED_SETTINGS = (784, 64, 128, 2, 10, 64, 128, 16)
_EXPECTED_MIN_ACCURACY = 0.75
_EXPECTED_HELDOUT_BATCHES = 4
_EXPECTED_INITIAL_ROLES = 5
_EXPECTED_TRAIN_STREAM = 0x5000_0000_0000_0007
_EXPECTED_HELDOUT_STREAM = 0x5000_0000_0000_0008
_FLOAT_PRECISION = 1e-12


def _synthetic_options(
    *,
    loader: SplitLoader = synthetic_splits,
    optimizer_variant: str | None = None,
    output_directory: Path | None = None,
) -> TaskGenerationOptions:
    def _unexpected_download(_cache: Path) -> dict[str, JsonValue]:
        raise AssertionError("offline test must not download")

    return TaskGenerationOptions(
        optimizer_variant=optimizer_variant,
        output_directory=output_directory,
        dataset_registry={
            "fashion_mnist": DatasetAdapter("fashion_mnist", loader, _unexpected_download)
        },
    )


def test_should_accept_committed_learning_task_settings_when_loaded_from_repository() -> None:
    # Given: the repository's committed benchmarks/learning-task-settings.json specification.
    # When: loading the learning task specification from the checkout root.
    settings = load_learning_settings(_REPO_ROOT)
    # Then: every network, batch, step, seed and optimizer parameter matches the design spec.
    actual = (
        settings.model_configuration.input_width,
        settings.model_configuration.model_width,
        settings.model_configuration.intermediate_width,
        settings.model_configuration.block_count,
        settings.model_configuration.output_width,
        settings.workload_configuration.batch_size,
        settings.step_count,
        settings.heldout_batch_count,
    )
    assert actual == _EXPECTED_SETTINGS
    assert settings.minimum_reference_accuracy == _EXPECTED_MIN_ACCURACY
    assert settings.model_configuration.output_bias is True
    assert settings.workload_configuration.loss_identity == "softmax_cross_entropy"
    assert settings.parameter_seed == "0x000000000000001f"
    assert settings.default_optimizer_variant == "adamw32"
    assert settings.supported_optimizer_variants == ("adamw32", "hybrid_blockwise_adamw8bit")


@pytest.mark.parametrize(
    "variant",
    [
        pytest.param("adamw32", id="adamw32"),
        pytest.param("hybrid_blockwise_adamw8bit", id="hybrid-8bit"),
    ],
)
def test_should_generate_authenticated_task_when_optimizer_variant_is_supported(
    tmp_path: Path,
    variant: str,
) -> None:
    # Given: a contained repository root, tiny learning settings and deterministic split slices.
    write_tiny_settings(tmp_path)
    # When: preparing the learning task and verifying initial state against a local config.
    prepared = prepare_learning_task(
        tmp_path, tmp_path / "cache", options=_synthetic_options(optimizer_variant=variant)
    )
    loaded = load_task(prepared.task_path)
    validate_task(tmp_path, prepared.workload_document, loaded)
    assert loaded.threshold is not None
    expected_guess = -(
        (2.0 / 8.0) * math.log(2.0 / 8.0)
        + (3.0 / 8.0) * math.log(3.0 / 8.0)
        + (3.0 / 8.0) * math.log(3.0 / 8.0)
    )
    expected_maximum = (2.0 * loaded.threshold.reference_loss + expected_guess) / 3.0
    assert abs(loaded.threshold.guess_loss - expected_guess) <= _FLOAT_PRECISION
    assert abs(loaded.threshold.maximum_loss - expected_maximum) <= _FLOAT_PRECISION
    assert loaded.threshold.minimum_reference_accuracy == _EXPECTED_MIN_ACCURACY
    assert (
        loaded.threshold.reference_accuracy is not None
        and _EXPECTED_MIN_ACCURACY <= loaded.threshold.reference_accuracy <= 1.0
    )
    retained_threshold = load_json(
        tmp_path / str(loaded.threshold.reference_record["path"]), "reference threshold"
    )
    assert retained_threshold["reference_accuracy"] == loaded.threshold.reference_accuracy
    assert retained_threshold["minimum_reference_accuracy"] == _EXPECTED_MIN_ACCURACY
    _, engine_outputs, local_configuration = local_execution_initial_state(variant)
    engine_execution = require_object(
        local_configuration["execution_configuration"], "execution_configuration"
    )
    engine_directory = tmp_path / "engine-init"
    (engine_directory / "outputs").mkdir(parents=True)
    report_outputs: list[JsonValue] = []
    for role, payload in engine_outputs.items():
        (engine_directory / "outputs" / role).write_bytes(payload)
        report_outputs.append(
            {
                "name": role,
                "path": f"outputs/{role}",
                "byte_count": str(len(payload)),
                "sha256": sha256_bytes(payload),
            }
        )
    (engine_directory / "request.json").write_bytes(
        canonical_json_bytes({"configuration": local_configuration})
    )
    validate_configuration_bytes(
        canonical_json_bytes(
            configuration(
                prepared.workload_document,
                engine_execution,
                training=True,
            )
        )
    )
    validate_configuration_bytes(
        canonical_json_bytes(
            inference_configuration(
                prepared.workload_document,
                engine_execution,
            )
        )
    )
    compared = compare_initial_state(
        tmp_path, engine_directory, {"outputs": report_outputs}, loaded.reference_initial_state
    )
    # Then: generated batches, thresholds and initial-state checks authenticate cleanly.
    assert prepared.cached is False
    assert len(loaded.heldout_batches) == _EXPECTED_HELDOUT_BATCHES
    assert len(compared) == _EXPECTED_INITIAL_ROLES


def test_should_reuse_cached_task_when_inputs_match_and_rebuild_when_settings_change(
    tmp_path: Path,
) -> None:
    # Given: a prepared task generated with default margin divisor 3.
    write_tiny_settings(tmp_path, divisor=3)
    options = _synthetic_options()
    first = prepare_learning_task(tmp_path, tmp_path / "cache", options=options)
    # When: preparing again unchanged, then changing settings divisor to rebuild cleanly.
    reused = prepare_learning_task(tmp_path, tmp_path / "cache", options=options)
    write_tiny_settings(tmp_path, divisor=4)
    rebuilt = prepare_learning_task(tmp_path, tmp_path / "cache", options=options)
    # Then: matching receipts reuse cached artifacts while settings changes regenerate them.
    assert first.cached is False
    assert reused.cached is True
    assert rebuilt.cached is False
    assert first.task.threshold is not None and rebuilt.task.threshold is not None
    assert rebuilt.task.threshold.maximum_loss < first.task.threshold.maximum_loss


def test_should_refuse_output_paths_when_escaping_root_or_traversing_symlink(
    tmp_path: Path,
) -> None:
    # Given: a repository root with an outside target directory and a symlinked output path.
    write_tiny_settings(tmp_path)
    outside = tmp_path.parent / "escaped-output"
    outside.mkdir(exist_ok=True)
    symlink_output = tmp_path / "build/linked"
    symlink_output.parent.mkdir(parents=True)
    symlink_output.symlink_to(outside)
    # When: trying escaping and symlinked output paths against the repository root.
    with pytest.raises(BenchmarkError, match="escapes repository"):
        prepare_learning_task(
            tmp_path,
            tmp_path / "cache",
            options=_synthetic_options(output_directory=Path("../escaped-output")),
        )
    with pytest.raises(BenchmarkError, match="symlink"):
        prepare_learning_task(
            tmp_path,
            tmp_path / "cache",
            options=_synthetic_options(output_directory=Path("build/linked")),
        )
    # Then: neither refused path produces a task descriptor outside or inside the link target.
    assert not (outside / "task.json").exists()


def test_should_pick_nonrepeating_prng_rows_when_dataset_module_stays_engine_free() -> None:
    # Given: the standalone fashion_mnist dataset module and PRNG-001 stream identifiers.
    dataset_source = (
        _REPO_ROOT / "tools/test-harness/src/kamerton_benchmark/learning/fashion_mnist.py"
    )
    tree = ast.parse(dataset_source.read_text(encoding="utf-8"))
    imported_modules = {
        *(node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)),
        *(
            alias.name
            for node in ast.walk(tree)
            if isinstance(node, ast.Import)
            for alias in node.names
        ),
    }
    # When: selecting non-repeating rows from train and held-out pool sizes with PRNG-001.
    train_rows = select_nonrepeating_indices(60000, 8192, stream_id=TRAIN_ROW_STREAM_ID, seed=31)
    heldout_rows = select_nonrepeating_indices(
        10000, 1024, stream_id=HELDOUT_ROW_STREAM_ID, seed=31
    )
    # Then: dataset module imports no engine code and PRNG-001 indices stay unique and shuffled.
    assert (TRAIN_ROW_STREAM_ID, HELDOUT_ROW_STREAM_ID) == (
        _EXPECTED_TRAIN_STREAM,
        _EXPECTED_HELDOUT_STREAM,
    )
    assert not any("kamerton_canonical" in name or "check" in name for name in imported_modules)
    assert len(set(train_rows.tolist())) == len(train_rows)
    assert len(set(heldout_rows.tolist())) == len(heldout_rows)
    assert train_rows.tolist() != list(range(len(train_rows)))
    assert heldout_rows.tolist() != list(range(len(heldout_rows)))
    assert np.array_equal(
        heldout_rows,
        select_nonrepeating_indices(10000, 1024, stream_id=HELDOUT_ROW_STREAM_ID, seed=31),
    )


def test_should_reject_out_of_range_words_when_selecting_indices_at_u32_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a 3-row pool where 0xFFFF_FFFF sits at the exact 2^32 - (2^32 % 3) rejection limit.
    blocks = iter([(0xFFFF_FFFF, 2, 0, 0)])
    monkeypatch.setattr(
        "kamerton_benchmark.learning.reference_task.philox4x32_10",
        lambda _counter, _key: next(blocks),
    )
    # When: selecting 2 unique indices from 3 rows across that boundary.
    selected = select_nonrepeating_indices(3, 2, stream_id=HELDOUT_ROW_STREAM_ID, seed=31)
    # Then: 0xFFFF_FFFF is rejected without modulo bias and word 2 selects index 2 first.
    assert selected.tolist() == [2, 1]


def test_should_refuse_task_when_reference_accuracy_falls_below_minimum(
    tmp_path: Path,
) -> None:
    # Given: tiny settings enforcing >= 0.75 accuracy and a held-out split with shifted labels.
    write_tiny_settings(tmp_path, minimum_accuracy=_EXPECTED_MIN_ACCURACY)

    def misaligned_splits(cache: Path, split: str) -> tuple[np.ndarray, np.ndarray]:
        images, labels = synthetic_splits(cache, split)
        if split == "test":
            return images, (labels + 1) % 3
        return images, labels

    # When: preparing a task whose canonical reference accuracy stays below the minimum bar.
    with pytest.raises(BenchmarkError, match="below minimum") as error_info:
        prepare_learning_task(
            tmp_path, tmp_path / "cache", options=_synthetic_options(loader=misaligned_splits)
        )
    # Then: task preparation refuses with BENCH_LEARNING_THRESHOLD and writes no active task.json.
    assert error_info.value.code == "BENCH_LEARNING_THRESHOLD"
    assert not (tmp_path / "build/benchmarks/learning-task/task.json").exists()


def test_should_match_prng001_known_answers_when_selecting_fashion_mnist_rows() -> None:
    # Given: PRNG-001 key for seed 0x1f and the two dedicated row stream identifiers.
    key = (0x1F, 0)
    train_counter = (0, 0, TRAIN_ROW_STREAM_ID & 0xFFFF_FFFF, TRAIN_ROW_STREAM_ID >> 32)
    heldout_counter = (0, 0, HELDOUT_ROW_STREAM_ID & 0xFFFF_FFFF, HELDOUT_ROW_STREAM_ID >> 32)
    # When: generating block 0 of Philox4x32-10 and the first 8 indices of each dataset pool.
    train_words = philox4x32_10(train_counter, key)
    heldout_words = philox4x32_10(heldout_counter, key)
    train_indices = select_nonrepeating_indices(
        60000, 8, stream_id=TRAIN_ROW_STREAM_ID, seed=0x1F
    ).tolist()
    heldout_indices = select_nonrepeating_indices(
        10000, 8, stream_id=HELDOUT_ROW_STREAM_ID, seed=0x1F
    ).tolist()
    # Then: every output matches its PRNG-001 known-answer vector.
    assert train_words == (0x20080B07, 0x675A866E, 0xD71D6B74, 0x7184AAE6)
    assert heldout_words == (0x3A2DFA98, 0xBC9F3586, 0xF3B1E7F4, 0x779289E1)
    assert train_indices == [38023, 14803, 29798, 35142, 17363, 6168, 33157, 54134]
    assert heldout_indices == [1800, 7021, 610, 4267, 4776, 8969, 41, 7288]


def test_should_pin_heldout_guess_loss_when_computed_on_documented_class_counts() -> None:
    # Given: exact held-out class counts of the 1024-row Fashion-MNIST slice across 10 classes.
    counts = (98, 92, 100, 109, 113, 111, 90, 102, 103, 106)
    labels = np.array(
        [label for label, count in enumerate(counts) for _ in range(count)], dtype=np.uint32
    )
    # When: computing the empirical class-prior cross-entropy in fp64.
    guess_loss = empirical_guess_loss(labels, len(counts))
    # Then: exact loss matches 2.3000365490873165 and learning.md documents it to 6 decimals.
    assert abs(guess_loss - 2.3000365490873165) <= _FLOAT_PRECISION
    docs_text = (_REPO_ROOT / "tools/docs-site/content/learning.md").read_text(encoding="utf-8")
    assert f"guess_loss = {guess_loss:.6f}" in docs_text


def test_should_regenerate_cached_task_when_cached_task_lacks_reference_accuracy(
    tmp_path: Path,
) -> None:
    # Given: a cached tiny learning task whose variant task.json was stripped of reference_accuracy.
    write_tiny_settings(tmp_path)
    options = _synthetic_options()
    prepared = prepare_learning_task(tmp_path, tmp_path / "cache", options=options)
    variant_task = (
        tmp_path
        / "build/benchmarks/learning-task/variants"
        / prepared.optimizer_variant
        / "task.json"
    )
    document = load_json(variant_task, "cached task")
    require_object(document["threshold"], "threshold").pop("reference_accuracy")
    variant_task.write_bytes(canonical_json_bytes(document))
    # When: preparing again on the same settings/splits.
    regenerated = prepare_learning_task(tmp_path, tmp_path / "cache", options=options)
    # Then: the incomplete cache entry is rejected and regenerated with reference_accuracy.
    assert regenerated.cached is False
    assert regenerated.task.threshold is not None
    assert regenerated.task.threshold.reference_accuracy is not None
