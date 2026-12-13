"""Paired train transport fixtures with exact ordinals, loss words and grammar mutations."""

from std.collections import (
    List,
)
from kamerton_mojo.runner.artifact.artifact_publication_types import (
    ArtifactWrite,
)
from kamerton_mojo.runner.report.report_parsing import (
    _ParsedReport,
)
from kamerton_mojo.runner.types import (
    ArtifactReference,
    EngineRequest,
    RunnerJsonValue,
)
from tests.runner.runner_graph_snapshot_tests import (
    _canonical,
    _field,
)
from tests.runner.runner_snapshot_producer_identity_tests import (
    _value,
)
from kamerton_mojo.runner.snapshot.snapshot_json import (
    array,
)
from kamerton_mojo.runner.train.train_request import (
    ordinal_text,
)
from tests.optimizer.state.optimizer_state_load_support import (
    _hash,
)
from tests.tensor_view_support import _contiguous, _data_type
from tests.runner.runner_dispatch_test_support import (
    _parse,
)
from tests.runner.runner_tensor_artifacts_tests import (
    _encode,
)
from tests.native.native_process_support import (
    _directory,
    _read,
    _request_bytes,
    _write_fixture,
)
from tests.native.native_training_process_support import (
    _training_fixture,
)
from tests.native.native_optimizer_process_support import (
    _retain_next_optimizer_outputs,
)


def _append_train_step_pairs(
    mut request: EngineRequest,
    mut writes: List[ArtifactWrite],
    count: Int,
    gap: Bool,
    late_overflow: Bool,
    input_bytes: List[UInt8],
    target_bytes: List[UInt8],
    overflow_bytes: List[UInt8],
) raises:
    for index in range(count):
        var spelling = ordinal_text(index + (1 if gap and index != 0 else 0))
        var input_path = "step-" + spelling + "-input.stpk"
        var target_path = "step-" + spelling + "-target.stpk"
        if not gap:
            writes.append(ArtifactWrite(input_path, input_bytes.copy(), False))
        request._inputs.append(
            ArtifactReference(
                "step_" + spelling + "_input",
                "kamerton:tensorpack:1.0",
                "application/vnd.kamerton.tensorpack.v1",
                input_path,
                String(len(input_bytes)),
                _hash(input_bytes),
            )
        )
        var overflow = late_overflow and index == count - 1
        writes.append(
            ArtifactWrite(
                target_path,
                overflow_bytes.copy() if overflow else target_bytes.copy(),
                False,
            )
        )
        request._inputs.append(
            ArtifactReference(
                "step_" + spelling + "_target",
                "kamerton:tensorpack:1.0",
                "application/vnd.kamerton.tensorpack.v1",
                target_path,
                String(len(overflow_bytes) if overflow else len(target_bytes)),
                _hash(overflow_bytes if overflow else target_bytes),
            )
        )


def _train_fixture(
    directory: String,
    count: Int = 2,
    late_overflow: Bool = False,
    gap: Bool = False,
    large_loss: Bool = False,
    unsafe_integer: Bool = False,
) raises -> EngineRequest:
    var starting = directory + "/starting"
    var step = _training_fixture(starting, True)
    var request = _parse(String(from_utf8=_request_bytes(step)))
    request._verb = "train"
    request._request_id = "native-train-sequence"
    if unsafe_integer:
        var configuration = _canonical(request.configuration()).replace(
            '"block_count":1', '"block_count":999999984306749400'
        )
        request._configuration = _value(configuration)
    request._inputs = List[ArtifactReference]()
    var writes = List[ArtifactWrite]()
    _directory(directory + "/outputs")
    for reference in step.inputs():
        if reference.name() == "input" or reference.name() == "target":
            continue
        request._inputs.append(reference)
        writes.append(
            ArtifactWrite(
                reference.path(),
                _read(starting + "/" + reference.path()),
                False,
            )
        )
    var input_bytes = _read(starting + "/input.stpk")
    var target_bytes = _read(starting + "/target.stpk")
    if large_loss:
        target_bytes = _encode(
            "target",
            _contiguous(
                [UInt64(0x4E6E6B28), UInt64(0x4E6E6B28)],
                [UInt64(1), UInt64(2)],
                _data_type("fp32"),
            ),
        )
    writes.append(ArtifactWrite("input.stpk", input_bytes.copy(), False))
    writes.append(ArtifactWrite("target.stpk", target_bytes.copy(), False))
    var overflow_bytes = _encode(
        "target",
        _contiguous(
            [UInt64(0x7F7FFFFF), UInt64(0x7F7FFFFF)],
            [UInt64(1), UInt64(2)],
            _data_type("fp32"),
        ),
    )
    if late_overflow:
        writes.append(
            ArtifactWrite("overflow-target.stpk", overflow_bytes.copy(), False)
        )
    _append_train_step_pairs(
        request,
        writes,
        count,
        gap,
        late_overflow,
        input_bytes,
        target_bytes,
        overflow_bytes,
    )
    var reversed = List[ArtifactReference]()
    for index in range(len(request._inputs) - 1, -1, -1):
        reversed.append(request._inputs[index])
    request._inputs = reversed^
    _retain_next_optimizer_outputs(request, step)
    request = _parse(String(from_utf8=_request_bytes(request)))
    writes.append(ArtifactWrite("request.json", _request_bytes(request), True))
    _write_fixture(directory, writes^)
    return request^


def _train_steps(report: _ParsedReport) raises -> List[RunnerJsonValue]:
    var value = _field(report.provenance, "train_steps")
    try:
        return array(value)
    except _:
        raise Error("native_train_steps_not_an_array")
