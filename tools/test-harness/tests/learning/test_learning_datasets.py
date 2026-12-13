"""Offline tests for named learning datasets and single-schema per-dataset settings."""

from __future__ import annotations

import ast
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from kamerton_benchmark import cli
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    load_json,
    require_array,
    require_object,
    validate_public_document,
)
from kamerton_benchmark.learning.datasets import (
    DEFAULT_DATASET,
    DatasetAdapter,
    download_dataset,
    registered_dataset_names,
    resolve_dataset,
)
from kamerton_benchmark.learning.route_cells import PlanPreparationOptions, prepare_learning_plan
from kamerton_benchmark.learning.settings import (
    DATASET_SETTINGS_DIRECTORY,
    SETTINGS_PATH,
    SETTINGS_SCHEMA,
    available_learning_datasets,
    load_learning_settings,
)
from kamerton_benchmark.learning.task_generation import TaskGenerationOptions, prepare_learning_task
from meas_policy_test_support import install_synthetic_meas_policy

from learning.learning_generation_support import synthetic_splits

_REPO_ROOT = Path(__file__).resolve().parents[4]
_DOCS_TOP_LEVEL_KEYS = frozenset(
    {
        "model_configuration",
        "workload_configuration",
        "step_count",
        "heldout_batch_count",
        "minimum_reference_accuracy",
        "parameter_seed",
    }
)


def _dataset_document(
    *,
    dataset: str,
    input_width: int,
    output_width: int,
    divisor: int = 3,
    schema: str = SETTINGS_SCHEMA,
) -> JsonObject:
    return {
        "schema": schema,
        "dataset": dataset,
        "step_count": 128,
        "heldout_batch_count": 4,
        "minimum_reference_accuracy": 0.75,
        "parameter_seed": "0x000000000000001f",
        "reference_numeric_mode": "bf16",
        "default_optimizer_variant": "adamw32",
        "supported_optimizer_variants": ["adamw32", "hybrid_blockwise_adamw8bit"],
        "model_configuration": {
            "input_width": input_width,
            "model_width": 4,
            "intermediate_width": 8,
            "block_count": 2,
            "output_width": output_width,
            "output_bias": True,
            "rms_epsilon": 1e-6,
        },
        "workload_configuration": {
            "batch_size": 2,
            "loss_identity": "softmax_cross_entropy",
        },
        "optimizer_recipe": {
            "learning_rate": 0.01,
            "beta_one": 0.9,
            "beta_two": 0.999,
            "optimizer_epsilon": 1e-8,
            "weight_decay": 0.1,
        },
        "threshold_margin": {
            "reference_weight": 2,
            "guess_weight": 1,
            "divisor": divisor,
        },
    }


def _write_two_dataset_settings(root: Path, *, second_divisor: int = 3) -> None:
    default_path = root / SETTINGS_PATH
    default_path.parent.mkdir(parents=True, exist_ok=True)
    default_path.write_text(
        json.dumps(_dataset_document(dataset="fashion_mnist", input_width=4, output_width=3)),
        encoding="utf-8",
    )
    second_path = root / DATASET_SETTINGS_DIRECTORY / "synthetic_shapes.json"
    second_path.parent.mkdir(parents=True, exist_ok=True)
    second_path.write_text(
        json.dumps(
            _dataset_document(
                dataset="synthetic_shapes",
                input_width=6,
                output_width=2,
                divisor=second_divisor,
            )
        ),
        encoding="utf-8",
    )


def _synthetic_binary_splits(_cache: Path, split: str) -> tuple[np.ndarray, np.ndarray]:
    if split == "train":
        rows = 256
        labels = np.array([index % 2 for index in range(rows)], dtype=np.uint32)
        images = np.zeros((rows, 6), dtype=np.float32)
        images[np.arange(rows), labels] = 1.0
        images[:, 5] = np.arange(rows, dtype=np.float32) / float(rows)
        return images, labels
    labels = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.uint32)
    images = np.zeros((labels.shape[0], 6), dtype=np.float32)
    images[np.arange(labels.shape[0]), labels] = 1.0
    return images, labels


def _unused_download(_cache: Path) -> JsonObject:
    raise AssertionError("offline test must not invoke download")


def test_should_load_committed_single_schema_settings_when_dataset_module_stays_engine_free() -> (
    None
):
    # Given: the repository's committed learning-task-settings.json and datasets.py source.
    datasets_source = _REPO_ROOT / "tools/test-harness/src/kamerton_benchmark/learning/datasets.py"
    tree = ast.parse(datasets_source.read_text(encoding="utf-8"))
    imported_modules = {
        *(node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)),
        *(
            alias.name
            for node in ast.walk(tree)
            if isinstance(node, ast.Import)
            for alias in node.names
        ),
    }
    raw_document = load_json(_REPO_ROOT / SETTINGS_PATH, "committed settings")
    # When: inspecting available datasets and loading default vs explicit fashion_mnist settings.
    available = available_learning_datasets(_REPO_ROOT)
    default_settings = load_learning_settings(_REPO_ROOT)
    named_settings = load_learning_settings(_REPO_ROOT, dataset="fashion_mnist")
    # Then: datasets.py stays engine-free, top-level keys stay intact, and single schema loads.
    assert not any("kamerton_canonical" in name or "check" in name for name in imported_modules)
    assert _DOCS_TOP_LEVEL_KEYS.issubset(raw_document.keys())
    assert registered_dataset_names() == (DEFAULT_DATASET,)
    assert available == ("fashion_mnist",)
    assert default_settings == named_settings
    assert named_settings.schema == SETTINGS_SCHEMA
    assert named_settings.dataset == "fashion_mnist"


def _stub_plan_dependencies(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    decisions = root / "spec/decisions"
    decisions.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(_REPO_ROOT / "spec/decisions/SCEN-001.json", decisions / "SCEN-001.json")
    install_synthetic_meas_policy(root)
    monkeypatch.setattr(
        "kamerton_benchmark.learning.route_cells.discover_registered_routes",
        lambda _root: __import__(
            "kamerton_benchmark.learning.route_discovery", fromlist=["discover_registered_routes"]
        ).discover_registered_routes(_REPO_ROOT),
    )
    monkeypatch.setattr(
        "kamerton_benchmark.learning.route_cells.build_route_binding",
        lambda _root, _out, _route, _opts: {
            "argv": ["/bin/true"],
            "environment": {},
            "runtime_inputs": [],
            "build_outputs": [{"path": "build/fake", "byte_count": 1, "sha256": "c" * 64}],
            "producer_identity_sha256": "c" * 64,
            "qualification": None,
            "gpu_device_path": None,
        },
    )


def test_should_isolate_tasks_plans_and_caches_when_multiple_named_datasets_are_configured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: two single-schema dataset files (default fashion_mnist + synthetic_shapes).
    _write_two_dataset_settings(tmp_path, second_divisor=3)
    registry = {
        "fashion_mnist": DatasetAdapter("fashion_mnist", synthetic_splits, _unused_download),
        "synthetic_shapes": DatasetAdapter(
            "synthetic_shapes", _synthetic_binary_splits, _unused_download
        ),
    }
    _stub_plan_dependencies(tmp_path, monkeypatch)
    # When: preparing both datasets, then mutating only synthetic_shapes.json and preparing a plan.
    first = prepare_learning_task(
        tmp_path,
        tmp_path / "cache",
        options=TaskGenerationOptions(dataset="fashion_mnist", dataset_registry=registry),
    )
    second = prepare_learning_task(
        tmp_path,
        tmp_path / "cache",
        options=TaskGenerationOptions(dataset="synthetic_shapes", dataset_registry=registry),
    )
    _write_two_dataset_settings(tmp_path, second_divisor=4)
    first_reused = prepare_learning_task(
        tmp_path,
        tmp_path / "cache",
        options=TaskGenerationOptions(dataset="fashion_mnist", dataset_registry=registry),
    )
    second_rebuilt = prepare_learning_task(
        tmp_path,
        tmp_path / "cache",
        options=TaskGenerationOptions(dataset="synthetic_shapes", dataset_registry=registry),
    )
    plan = prepare_learning_plan(
        tmp_path,
        second_rebuilt,
        options=PlanPreparationOptions(
            route_selector="dotnet-optimized",
            lock_path=tmp_path / "machine.lock",
            power_profile="performance",
        ),
    )
    # Then: folder, plan_id, profile_id, manifest, route-status, and caches stay isolated.
    assert available_learning_datasets(tmp_path) == ("fashion_mnist", "synthetic_shapes")
    assert first.output_directory == tmp_path / "build/benchmarks/learning-task"
    assert second.output_directory == tmp_path / "build/benchmarks/learning-task-synthetic-shapes"
    assert first_reused.cached is True
    assert second_rebuilt.cached is False
    manifest = load_json(
        second_rebuilt.workload_path.parent / "scenario-manifest.json", "scenario manifest"
    )
    assert manifest["dataset"] == "synthetic_shapes"
    assert plan.plan is not None
    assert plan.plan.plan_id == "learning-task-synthetic-shapes-adamw32"
    assert plan.plan.cells[0].profile_id == "synthetic-shapes-adamw32"
    route_status = load_json(plan.route_status_path, "route status")
    assert route_status["dataset"] == "synthetic_shapes"


@pytest.mark.parametrize(
    ("dataset_name", "expected_message"),
    [
        pytest.param("missing_dataset", "unknown learning dataset 'missing_dataset'", id="unknown"),
        pytest.param("../escape", "invalid learning dataset name", id="path-traversal"),
        pytest.param("FashionMNIST", "invalid learning dataset name", id="uppercase"),
        pytest.param("", "invalid learning dataset name", id="empty"),
    ],
)
def test_should_refuse_unknown_or_invalid_dataset_name_when_resolving_settings_or_registry(
    tmp_path: Path, dataset_name: str, expected_message: str
) -> None:
    # Given: two configured datasets (fashion_mnist and synthetic_shapes).
    _write_two_dataset_settings(tmp_path)
    # When: resolving a missing or syntactically invalid dataset name in settings and registry.
    with pytest.raises(BenchmarkError, match=expected_message) as settings_error:
        load_learning_settings(tmp_path, dataset=dataset_name)
    with pytest.raises(BenchmarkError, match=expected_message) as registry_error:
        resolve_dataset(dataset_name)
    # Then: both settings lookup and registry lookup fail closed with BENCH_LEARNING_DATASET.
    assert settings_error.value.code == "BENCH_LEARNING_DATASET"
    assert registry_error.value.code == "BENCH_LEARNING_DATASET"


@pytest.mark.parametrize(
    ("filename", "document", "expected_code", "expected_message"),
    [
        pytest.param(
            "wrong_name.json",
            _dataset_document(dataset="synthetic_shapes", input_width=6, output_width=2),
            "BENCH_LEARNING_DATASET",
            "declares dataset 'synthetic_shapes'",
            id="filename-mismatch",
        ),
        pytest.param(
            "fashion_mnist.json",
            _dataset_document(dataset="fashion_mnist", input_width=4, output_width=3),
            "BENCH_LEARNING_DATASET",
            "duplicate learning dataset settings for 'fashion_mnist'",
            id="duplicate-default-dataset",
        ),
        pytest.param(
            "broken_sibling.json",
            {"schema": SETTINGS_SCHEMA, "dataset": "broken_sibling", "step_count": 128},
            "BENCH_SCHEMA_FIELDS",
            "learning task settings",
            id="malformed-unselected-sibling",
        ),
        pytest.param(
            "future_schema.json",
            _dataset_document(
                dataset="future_schema",
                input_width=4,
                output_width=3,
                schema="kamerton.learning-task-settings/v2",
            ),
            "BENCH_LEARNING_TASK",
            "learning task settings version is unsupported",
            id="unsupported-version",
        ),
    ],
)
def test_should_refuse_malformed_dataset_settings_files_when_loading_datasets(
    tmp_path: Path,
    filename: str,
    document: JsonObject,
    expected_code: str,
    expected_message: str,
) -> None:
    # Given: a valid default settings file and one malformed file in benchmarks/learning-datasets/.
    default_path = tmp_path / SETTINGS_PATH
    default_path.parent.mkdir(parents=True)
    default_path.write_text(
        json.dumps(_dataset_document(dataset="fashion_mnist", input_width=4, output_width=3)),
        encoding="utf-8",
    )
    bad_path = tmp_path / DATASET_SETTINGS_DIRECTORY / filename
    bad_path.parent.mkdir(parents=True)
    bad_path.write_text(json.dumps(document), encoding="utf-8")
    # When: loading learning settings.
    with pytest.raises(BenchmarkError, match=expected_message) as failure:
        load_learning_settings(tmp_path)
    # Then: malformed dataset settings fail closed immediately.
    assert failure.value.code == expected_code


@pytest.mark.parametrize(
    ("fault", "expected_message"),
    [
        pytest.param(
            "symlink-default", "learning-task settings cannot be a symlink", id="sym-file"
        ),
        pytest.param(
            "symlink-dir", "learning datasets directory cannot be a symlink", id="sym-dir"
        ),
        pytest.param("symlink-child", "unexpected entry 'linked.json'", id="sym-child"),
        pytest.param("non-json-child", "unexpected entry 'notes.txt'", id="non-json"),
    ],
)
def test_should_refuse_symlinks_and_non_json_entries_when_loading_dataset_settings(
    tmp_path: Path, fault: str, expected_message: str
) -> None:
    # Given: a workspace with a symlinked settings file/folder, symlinked child, or non-JSON file.
    default_doc = json.dumps(
        _dataset_document(dataset="fashion_mnist", input_width=4, output_width=3)
    )
    default_path = tmp_path / SETTINGS_PATH
    default_path.parent.mkdir(parents=True)
    if fault == "symlink-default":
        target = tmp_path / "external.json"
        target.write_text(default_doc, encoding="utf-8")
        default_path.symlink_to(target)
    else:
        default_path.write_text(default_doc, encoding="utf-8")
    extra_dir = tmp_path / DATASET_SETTINGS_DIRECTORY
    if fault == "symlink-dir":
        real_dir = tmp_path / "external-datasets"
        real_dir.mkdir()
        extra_dir.symlink_to(real_dir)
    elif fault == "symlink-child":
        extra_dir.mkdir()
        target = tmp_path / "linked.json"
        target.write_text(default_doc, encoding="utf-8")
        (extra_dir / "linked.json").symlink_to(target)
    elif fault == "non-json-child":
        extra_dir.mkdir()
        (extra_dir / "notes.txt").write_text("not json", encoding="utf-8")
    # When: loading learning dataset settings.
    with pytest.raises(BenchmarkError, match=expected_message) as failure:
        load_learning_settings(tmp_path)
    # Then: symlinks and non-JSON entries fail closed with BENCH_LEARNING_TASK.
    assert failure.value.code == "BENCH_LEARNING_TASK"


def test_should_route_named_dataset_download_and_refuse_unknown_when_invoked_from_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Given: a valid repository root and a stubbed fashion_mnist dataset downloader.
    (tmp_path / ".git").mkdir()
    sample_cache: JsonObject = {
        "schema": "kamerton.dataset-cache/v1",
        "title": "Synthetic Cache",
        "source_url": "https://example.invalid/dataset",
        "source_revision": "0" * 40,
        "retrieved_date": "2026-11-22",
        "files": [
            {"name": f"file-{index}.gz", "status": "cached", "sha256": f"{index}" * 64}
            for index in range(4)
        ],
        "training_executed": False,
    }
    captured: list[tuple[str, Path]] = []

    def fake_download(name: str, cache: Path) -> JsonObject:
        captured.append((name, cache))
        return download_dataset(
            name,
            cache,
            registry={
                "fashion_mnist": DatasetAdapter(
                    "fashion_mnist", synthetic_splits, lambda _c: sample_cache
                )
            },
        )

    monkeypatch.setattr("kamerton_benchmark.learning.cli.download_dataset", fake_download)
    # When: running learning download with a valid named dataset and with an unknown dataset.
    ok_code = cli.main(
        [
            "learning",
            "download",
            "--dataset",
            "fashion_mnist",
            "--cache",
            str(tmp_path / "cache"),
            "--repository-root",
            str(tmp_path),
            "--json",
        ]
    )
    ok_envelope = require_object(json.loads(capsys.readouterr().out), "ok envelope")
    bad_code = cli.main(
        [
            "learning",
            "download",
            "--dataset",
            "unknown_dataset",
            "--cache",
            str(tmp_path / "cache"),
            "--repository-root",
            str(tmp_path),
            "--json",
        ]
    )
    bad_envelope = require_object(json.loads(capsys.readouterr().out), "bad envelope")
    # Then: valid download succeeds with valid envelope and unknown dataset fails closed.
    assert ok_code == 0
    validate_public_document(_REPO_ROOT, "command-envelope.schema.json", ok_envelope)
    assert captured[0][0] == "fashion_mnist"
    assert bad_code == 1
    validate_public_document(_REPO_ROOT, "command-envelope.schema.json", bad_envelope)
    error = require_object(require_array(bad_envelope["errors"], "errors")[0], "error")
    assert error["code"] == "BENCH_LEARNING_DATASET"
    assert "unknown learning dataset 'unknown_dataset'" in str(error["message"])
