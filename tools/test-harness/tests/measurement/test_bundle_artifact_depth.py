"""Direct depth-9 admission and depth-10 refusal controls for preflight and bundle verify."""

from __future__ import annotations

from pathlib import Path

import pytest
from benchmark_measurement_support import create_measurement_repository, reference
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    require_array,
    require_object,
)
from kamerton_benchmark.measurement.measurement_work import (
    _MAXIMUM_BUNDLE_DEPTH,
    preflight_measurement,
)
from kamerton_benchmark.models import load_plan
from kamerton_benchmark.results.verify import _MAXIMUM_PATH_PARTS, _verify_inventory
from kamerton_benchmark.storage.artifacts import file_record

_DEPTH_NINE_ROUTE_RELATIVE = (
    f"build/benchmark/runtime-observations/obs-01/capabilities/outputs/payloads/{'a' * 64}"
)
_DEPTH_TEN_ROUTE_RELATIVE = (
    f"build/benchmark/runtime-observations/obs-01/capabilities/outputs/payloads/extra/{'b' * 64}"
)
_EXPECTED_MAX_DEPTH = 9


def test_should_admit_depth_nine_and_refuse_depth_ten_when_preflight_checks_retained_routes(
    tmp_path: Path,
) -> None:
    # Given: a valid measurement repository with a depth-9 JAX capability sidecar route input.
    fake = create_measurement_repository(tmp_path)
    sidecar = fake.root / _DEPTH_NINE_ROUTE_RELATIVE
    sidecar.parent.mkdir(parents=True, exist_ok=True)
    sidecar.write_bytes(b"jax-capability-sidecar")
    plan = load_plan(fake.root, fake.plan)
    cell = plan.cells[0]
    runtime_inputs = require_array(
        require_object(cell.route_binding, "route")["runtime_inputs"], ""
    )
    runtime_inputs.append(reference(fake.root, _DEPTH_NINE_ROUTE_RELATIVE))
    assert _MAXIMUM_BUNDLE_DEPTH == _EXPECTED_MAX_DEPTH
    assert len(Path("route-inputs", _DEPTH_NINE_ROUTE_RELATIVE).parts) == _EXPECTED_MAX_DEPTH

    # When: preflight validates the depth-9 closure, then a depth-10 closure.
    preflight_measurement(fake.root, plan, cell)
    too_deep = fake.root / _DEPTH_TEN_ROUTE_RELATIVE
    too_deep.parent.mkdir(parents=True, exist_ok=True)
    too_deep.write_bytes(b"too-deep-sidecar")
    runtime_inputs.append(reference(fake.root, _DEPTH_TEN_ROUTE_RELATIVE))
    assert len(Path("route-inputs", _DEPTH_TEN_ROUTE_RELATIVE).parts) == _EXPECTED_MAX_DEPTH + 1
    with pytest.raises(BenchmarkError) as refusal:
        preflight_measurement(fake.root, plan, cell)

    # Then: depth 9 passes preflight while depth 10 fails closed with BENCH_ARTIFACT_DEPTH.
    assert refusal.value.code == "BENCH_ARTIFACT_DEPTH"
    assert "depth nine" in str(refusal.value)


def test_should_admit_depth_nine_and_refuse_depth_ten_when_verify_checks_bundle_inventory(
    tmp_path: Path,
) -> None:
    # Given: a result bundle containing a depth-9 retained capability payload sidecar.
    bundle = tmp_path / "result-bundle"
    bundle.mkdir()
    (bundle / "manifest.json").write_bytes(canonical_json_bytes({"schema": "placeholder"}))
    depth_nine_rel = f"route-inputs/{_DEPTH_NINE_ROUTE_RELATIVE}"
    depth_nine_file = bundle / depth_nine_rel
    depth_nine_file.parent.mkdir(parents=True, exist_ok=True)
    depth_nine_file.write_bytes(b"retained-depth-nine")
    depth_nine_manifest: JsonObject = {
        "file_count": 1,
        "files": [file_record(bundle, depth_nine_file)],
    }
    assert _MAXIMUM_PATH_PARTS == _EXPECTED_MAX_DEPTH
    assert len(Path(depth_nine_rel).parts) == _EXPECTED_MAX_DEPTH

    # When: bundle inventory replay verifies the depth-9 bundle, then a depth-10 bundle.
    verified = _verify_inventory(bundle, depth_nine_manifest)
    depth_ten_bundle = tmp_path / "result-bundle-too-deep"
    depth_ten_bundle.mkdir()
    (depth_ten_bundle / "manifest.json").write_bytes(canonical_json_bytes({"schema": "x"}))
    depth_ten_rel = f"route-inputs/{_DEPTH_TEN_ROUTE_RELATIVE}"
    depth_ten_file = depth_ten_bundle / depth_ten_rel
    depth_ten_file.parent.mkdir(parents=True, exist_ok=True)
    depth_ten_file.write_bytes(b"retained-depth-ten")
    depth_ten_manifest: JsonObject = {
        "file_count": 1,
        "files": [file_record(depth_ten_bundle, depth_ten_file)],
    }
    assert len(Path(depth_ten_rel).parts) == _EXPECTED_MAX_DEPTH + 1
    with pytest.raises(BenchmarkError) as refusal:
        _verify_inventory(depth_ten_bundle, depth_ten_manifest)

    # Then: depth 9 verifies cleanly while depth 10 fails closed with BENCH_ARTIFACT_PATH.
    assert depth_nine_rel in verified
    assert refusal.value.code == "BENCH_ARTIFACT_PATH"
    assert "exceeds bound" in str(refusal.value)
