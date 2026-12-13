"""Prepared physical phase-composition proof; never substituted by host kernel receipts."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, cast

import pytest

from kamerton_triton.configuration import LossIdentity, NumericDataType
from tests.runner.ordinary.forward.ordinary_forward_test_support import request_document
from tests.runtime.device_observation_test_support import require_observed_device

pytestmark = pytest.mark.rocm


def _run(directory: Path, document: dict[str, Any], label: str) -> dict[str, Any]:
    request = directory / f"{label}.json"
    request.write_bytes(json.dumps(document).encode())
    report_path = directory / document["output_directory"] / "report.json"
    process = subprocess.run(
        [
            sys.executable,
            "-m",
            "kamerton_triton.runner",
            document["verb"],
            "--request",
            str(request),
            "--report",
            str(report_path),
        ],
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
        capture_output=True,
        timeout=180,
        check=False,
    )
    assert process.returncode == 0, (
        process.stdout,
        process.stderr,
        report_path.read_bytes() if report_path.exists() else None,
    )
    assert process.stdout == process.stderr == b""
    report = cast(dict[str, Any], json.loads(report_path.read_bytes()))
    for item in report["outputs"]:
        payload = (directory / item["path"]).read_bytes()
        assert len(payload) == int(item["byte_count"])
        assert hashlib.sha256(payload).hexdigest() == item["sha256"]
    return report


def _republish(
    directory: Path,
    forward: dict[str, Any],
    source: tuple[dict[str, Any], dict[str, Any]],
    original_report: dict[str, Any],
) -> dict[str, Any]:
    cache, producer = source
    dump = dict(
        forward,
        verb="dump-activations",
        output_directory="dump",
        configuration=dict(forward["configuration"], workload_configuration=None),
        inputs=[cache, producer],
        expected_outputs=[
            dict(forward["expected_outputs"][0], name="activation_cache", path="dump/cache.tpk")
        ],
    )
    report = _run(directory, dump, "dump")
    assert (directory / "dump/cache.tpk").read_bytes() == (directory / cache["path"]).read_bytes()
    assert report["provenance"]["snapshots"] == original_report["provenance"]["snapshots"]
    return cast(dict[str, Any], report["outputs"][0])


@pytest.mark.parametrize(
    "dtype", (NumericDataType.FP32, NumericDataType.BF16), ids=("fp32", "bf16")
)
@pytest.mark.parametrize(
    "loss", (LossIdentity.MEAN_SQUARED_ERROR, LossIdentity.SOFTMAX_CROSS_ENTROPY), ids=("mse", "ce")
)
def should_match_separate_process_cache_backward_to_monolithic_backward_exactly(
    tmp_path: Path, dtype: NumericDataType, loss: LossIdentity
) -> None:
    # Given: actual hardware and one complete configuration/parameter/input/target identity.
    require_observed_device()
    forward = cast(dict[str, Any], request_document(tmp_path, dtype=dtype, loss=loss))
    output = forward["expected_outputs"][0]
    forward["expected_outputs"].append(
        dict(output, name="activation_cache", path="outputs/cache.tpk")
    )
    report = _run(tmp_path, forward, "forward")
    cache = next(item for item in report["outputs"] if item["name"] == "activation_cache")
    report_bytes = (tmp_path / "outputs/report.json").read_bytes()
    producer = {
        "name": "activation_cache_report",
        "path": "outputs/report.json",
        "contract_id": forward["contract_id"],
        "media_type": "application/json",
        "byte_count": str(len(report_bytes)),
        "sha256": hashlib.sha256(report_bytes).hexdigest(),
    }
    # A republication carries identical bytes, but the original forward report remains authority.
    cache = _republish(tmp_path, forward, (cache, producer), report)
    cached = dict(
        forward,
        verb="backward-from-cache",
        output_directory="cached",
        inputs=[
            cache,
            producer,
            *(item for item in forward["inputs"] if item["name"] in ("parameters", "target")),
        ],
        expected_outputs=[
            dict(output, name=name, path=f"cached/{name}.tpk")
            for name in ("backward_output", "gradient_snapshot")
        ],
    )
    direct = dict(
        forward,
        verb="backward",
        output_directory="direct",
        expected_outputs=[
            dict(output, name=name, path=f"direct/{name}.tpk")
            for name in ("backward_output", "gradient_snapshot")
        ],
    )

    # When: distinct processes restore/consume the cache and execute monolithic backward.
    cached_report = _run(tmp_path, cached, "cached")
    direct_report = _run(tmp_path, direct, "direct")

    # Then: both complete payloads and gradient source/target/generation identities are exact.
    for name in ("backward_output", "gradient_snapshot"):
        assert (tmp_path / f"cached/{name}.tpk").read_bytes() == (
            tmp_path / f"direct/{name}.tpk"
        ).read_bytes()
    left = cached_report["provenance"]["snapshots"][0]
    right = direct_report["provenance"]["snapshots"][0]
    for name in (
        "configuration_sha256",
        "parameter_generation_id",
        "parameter_fingerprint_sha256",
        "input_artifact_identities",
        "target_artifact_identity",
    ):
        assert left[name] == right[name]
