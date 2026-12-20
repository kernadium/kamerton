"""Regression tests for shallow, plan-isolated Rust training staging under depth nine."""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path

import pytest
from kamerton_benchmark.forward_session import route_outputs
from kamerton_benchmark.jsonio import require_array, require_object, require_string
from kamerton_benchmark.measurement.measurement_work import _MAXIMUM_BUNDLE_DEPTH
from kamerton_benchmark.models import load_plan
from kamerton_benchmark.runtime import runtime_identity
from kamerton_benchmark.runtime.registered_output_staging import STAGING_ROLE
from learning.learning_route_support import stub_source_identity

from training_timing.training_plan_support import (
    plan_options,
    prepared_index,
    route_points,
    training_checkout,
)

_EXPECTED_MAX_BUNDLE_DEPTH = 9
_EXPECTED_RECEIPT_DEPTH = 7
_EXPECTED_ISOLATED_STAGING_COUNT = 3


def _install_real_rust_staging_checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = training_checkout(tmp_path, monkeypatch)
    # Build a realistic multiply linked Cargo output at the registered rust_educational path.
    rust_binary = (
        root / "build/rust/x86_64-unknown-linux-gnu/release/kamerton-engine-rust_educational"
    )
    rust_binary.parent.mkdir(parents=True, exist_ok=True)
    rust_binary.write_bytes(b"\x7fELF-rust-educational-stub")
    rust_binary.chmod(0o755)
    os.link(rust_binary, rust_binary.with_suffix(".cargo-hardlink"))
    cargo_lock = root / "src/rust/Cargo.lock"
    cargo_lock.parent.mkdir(parents=True, exist_ok=True)
    cargo_lock.write_text("# stub Cargo.lock\n", encoding="utf-8")

    monkeypatch.setattr(
        route_outputs,
        "rust_executable",
        lambda _root, _engine_id, **_kwargs: rust_binary,
    )
    monkeypatch.setattr(
        route_outputs,
        "dependency_witness",
        lambda _binary, record, _child: {
            "schema": "kamerton.rust-dependency-witness/v1",
            "executable": record,
            "dependencies": [],
        },
    )
    monkeypatch.setattr(runtime_identity, "source_identity", stub_source_identity)
    return root


def _receipt_path(root: Path, plan_path: Path) -> str:
    plan = load_plan(root, plan_path)
    binding = require_object(plan.cells[0].route_binding, "route_binding")
    runtime_inputs = require_array(binding["runtime_inputs"], "runtime_inputs")
    receipts = [
        require_string(require_object(item, "runtime_input")["path"], "path")
        for item in runtime_inputs
        if require_object(item, "runtime_input").get("role") == STAGING_ROLE
    ]
    assert len(receipts) == 1
    return receipts[0]


@pytest.mark.parametrize(
    "output_dir",
    (
        pytest.param(
            Path("build/benchmark/run1/training-plans/rust-educational"),
            id="in-repo-campaign-depth-5",
        ),
        pytest.param(
            Path("build/benchmark/campaign-training-plans/0123456789abcdef/rust-educational"),
            id="out-of-repo-campaign-depth-5",
        ),
    ),
)
def test_should_admit_rust_training_plan_within_bundle_depth_nine_when_nested_at_campaign_depth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, output_dir: Path
) -> None:
    # Given: a checkout with a multiply linked Rust binary and a depth-5 campaign plan directory.
    root = _install_real_rust_staging_checkout(tmp_path, monkeypatch)
    options = replace(plan_options(root, "rust-educational"), output_directory=output_dir)

    # When: training plans are prepared and preflighted under the real depth-nine verifier rule.
    index = prepared_index(root, options)
    points = route_points(index)["rust-educational"]

    # Then: every point is admitted with depth-9 cap intact and every retained path <= 9 parts.
    assert _MAXIMUM_BUNDLE_DEPTH == _EXPECTED_MAX_BUNDLE_DEPTH
    assert points and all(point["status"] == "admitted" for point in points)
    plan_ref = require_object(points[0]["plan"], "plan")
    loaded = load_plan(root, Path(require_string(plan_ref["path"], "path")))
    binding = require_object(loaded.cells[0].route_binding, "route_binding")
    runtime_inputs = require_array(binding["runtime_inputs"], "runtime_inputs")
    retained_paths = [
        require_string(require_object(item, "runtime_input")["path"], "path")
        for item in runtime_inputs
    ]
    receipt = _receipt_path(root, Path(require_string(plan_ref["path"], "path")))
    assert receipt.startswith("build/benchmark/training-staging/rust-educational-")
    assert receipt.endswith("/deployment/receipt.json")
    assert len(Path("route-inputs", receipt).parts) == _EXPECTED_RECEIPT_DEPTH
    assert all(
        len(Path("route-inputs", path).parts) <= _MAXIMUM_BUNDLE_DEPTH for path in retained_paths
    )


def test_should_isolate_rust_staging_directories_when_preparing_separate_plans_or_attempts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a checkout with a multiply linked Rust binary and three distinct plan/attempt outputs.
    root = _install_real_rust_staging_checkout(tmp_path, monkeypatch)
    attempt_1_dir = Path("build/benchmark/run1/training-plans/rust-educational")
    attempt_2_dir = Path("build/benchmark/run1/training-plans/rust-educational-attempt-2")
    second_run_dir = Path("build/benchmark/run2/training-plans/rust-educational")

    # When: preparing Attempt 1, then Attempt 2, then a separate campaign run for the same route.
    receipts: list[str] = []
    for output_dir in (attempt_1_dir, attempt_2_dir, second_run_dir):
        options = replace(plan_options(root, "rust-educational"), output_directory=output_dir)
        index = prepared_index(root, options)
        point = route_points(index)["rust-educational"][0]
        assert point["status"] == "admitted"
        plan_path = Path(require_string(require_object(point["plan"], "plan")["path"], "path"))
        receipts.append(_receipt_path(root, plan_path))

    # Then: each plan/attempt receives a distinct staging directory and earlier files remain intact.
    assert len(set(receipts)) == _EXPECTED_ISOLATED_STAGING_COUNT
    for receipt in receipts:
        assert (root / receipt).is_file()
        assert (root / receipt).parent.parent.joinpath("dependency-witness.json").is_file()
