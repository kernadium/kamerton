"""Public-forward guard custody controls. The fixture worker is not a measured engine."""

from contextlib import closing
from dataclasses import replace
from pathlib import Path
from shutil import copytree
from typing import cast

import numpy as np
import pytest
from kamerton_benchmark.comparison.identity import PINNED_TORCH_VERSION
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    load_json,
    require_array,
    require_object,
)
from kamerton_benchmark.runtime import pytorch_fp32_replay as replay
from kamerton_benchmark.runtime.route_inputs import authenticated_reference
from kamerton_benchmark.storage.store import FileStore
from kamerton_benchmark.storage.stored_answers import (
    answers_root,
    stored_case_artifacts,
)
from kamerton_benchmark.supervision.worker import WorkerClient
from kamerton_canonical.runner.artifacts.artifact_records import stored_tensor_records
from kamerton_canonical.tensorpack import TensorDType, encode_tensorpack
from learning.learning_fake_route import (
    _report,
    _success_response,
    _write_outputs,
    fp32_array,
    tensorpack,
)

from measurement.test_pytorch_fp32_timing_guard import _pytorch_execution, _source_binding

_ROOT = Path(__file__).resolve().parents[4]
_PHASE_COUNT = 15
_IDENTITY = _source_binding() | {"packages": [{"name": "torch", "version": PINNED_TORCH_VERSION}]}


class FixtureWorker:
    """Publish the stored result as TEST-ONLY output; production must read the real engine."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.calls: list[str] = []

    def execute(
        self, relative: str, timeout: int, verb: str, *, measure: bool, deadline_ns: int
    ) -> JsonObject:
        assert (verb, measure, timeout, deadline_ns) == ("forward", False, 5, 999)
        self.calls.append(relative)
        directory = self.directory / relative
        roster, phase = relative.removeprefix("fp32-").rsplit("-", 1)
        roles = stored_case_artifacts(_ROOT, roster, "fp32")
        stored = authenticated_reference(answers_root(_ROOT), roles[phase + "_expected_forward"])
        (expected,) = [
            row for row in stored_tensor_records(stored) if row.name in ("logits", "prediction")
        ]
        output = encode_tensorpack((replace(expected, name="output"),))
        _publish_fixture(directory, output)
        return _success_response(directory)


def _publish_fixture(directory: Path, output: bytes) -> None:
    request = load_json(directory / "request.json", "test request", canonical=True)
    outputs = _write_outputs(directory, request, {"output": output})
    report = _report(request, canonical_json_bytes(request), outputs)
    (directory / "outputs/report.json").write_bytes(canonical_json_bytes(report))


@pytest.fixture(scope="module")
def guard_example(tmp_path_factory: pytest.TempPathFactory) -> Path:
    directory = tmp_path_factory.mktemp("pytorch-fp32")
    worker = FixtureWorker(directory)
    with closing(FileStore(directory)) as store:
        replay.check_public_forwards(
            _ROOT,
            store.root,
            _pytorch_execution("cpu", "bf16"),
            _IDENTITY,
            replay.UntimedForwards(store, cast(WorkerClient, worker), 5, 999),
        )
    assert len(set(worker.calls)) == len(worker.calls) == _PHASE_COUNT
    return directory


@pytest.mark.parametrize(
    ("change", "reason"),
    (
        ("none", None),
        ("weights", "ordinary artifact identity differs"),
        ("device", "retained forward request differs from pinned inputs"),
        ("receipt", "retained FP32 differences do not match public outputs"),
    ),
    ids=("unmodified", "changed-weight-bytes", "wrong-device", "changed-score"),
)
def test_should_recompute_drift_from_pinned_operands_when_replaying_public_outputs(
    tmp_path: Path, guard_example: Path, change: str, reason: str | None
) -> None:
    # Given: all fifteen supervised public-request controls, with one optional substitution.
    directory = copytree(guard_example, tmp_path / "observation")
    execution = _pytorch_execution("rocm" if change == "device" else "cpu", "bf16")
    receipt = directory / "fp32-setup.json"
    if change == "weights":
        weight = directory / "fp32-2b-apply02/inputs/parameters"
        payload = weight.read_bytes()
        weight.write_bytes(payload[:-1] + bytes([payload[-1] ^ 1]))
    elif change == "receipt":
        record = load_json(receipt, "observation")
        first = require_object(require_array(record["rows"], "rows")[0], "first phase")
        first["max_abs"] = 1e-8
        receipt.write_bytes(canonical_json_bytes(record))
    # When: replaying retained public forwards without launching a worker.
    # Then: only the unchanged inputs and numbers join; substitutions fail.
    if reason is None:
        replay.check_public_forwards(_ROOT, directory, execution, _IDENTITY)
        assert len(require_array(load_json(receipt, "observation")["rows"], "rows")) == _PHASE_COUNT
    else:
        with pytest.raises(BenchmarkError, match=reason):
            replay.check_public_forwards(_ROOT, directory, execution, _IDENTITY)


def test_should_stop_before_timing_when_wrong_output_has_internally_consistent_report(
    tmp_path: Path, guard_example: Path
) -> None:
    # Given: the intermediate phase has a valid report and digest but a wrong numerical answer.
    directory = copytree(guard_example, tmp_path / "observation")
    phase = directory / "fp32-2b-apply02"
    values = fp32_array((phase / "outputs/output").read_bytes()).copy()
    values.flat[0] += 0.125
    _publish_fixture(phase, tensorpack("output", values))
    # When: checking public forward outputs against the stored numerical ceiling.
    # Then: verification stops on the device's numerical ceiling before reading the receipt.
    with pytest.raises(BenchmarkError, match="tenfold setup drift ceiling"):
        replay.check_public_forwards(_ROOT, directory, _pytorch_execution("cpu", "bf16"), _IDENTITY)


@pytest.mark.parametrize(
    ("fault", "reason"),
    (
        ("shape", "forward output dtype or shape differs"),
        ("nonfinite", "forward output difference is not finite"),
        ("role", "forward did not yield the declared output"),
        ("dtype", "forward output dtype or shape differs"),
    ),
    ids=("same-count-wrong-shape", "nonfinite-output", "wrong-output-role", "bf16-output"),
)
def test_should_reject_uncomparable_forward_outputs_even_when_the_byte_count_matches(
    fault: str, reason: str
) -> None:
    # Given: two FP32 words with the same byte length but an inadmissible output.
    values = np.array([0.0, 1.0], dtype="<f4")
    expected = tensorpack("logits", values)
    if fault == "nonfinite":
        values[1] = np.inf
    candidate = tensorpack(
        "logits" if fault == "role" else "output",
        values.reshape(1, 2) if fault == "shape" else values,
    )
    if fault == "dtype":
        (output,) = stored_tensor_records(candidate)
        candidate = encode_tensorpack((replace(output, dtype=TensorDType.BF16, payload=bytes(4)),))
    # When: computing FP32 output differences for the malformed candidate.
    # Then: none of the malformed outputs can supply an FP32 distance.
    with pytest.raises(BenchmarkError, match=reason):
        replay._differences(expected, candidate, "logits")
