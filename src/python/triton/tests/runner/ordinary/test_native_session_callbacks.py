"""Real ordinary admission/capture behind replaced device seams; no GPU qualification."""

import json
from pathlib import Path

import pytest
import rfc8785
import torch
from kamerton_canonical.configuration.codec import canonical_bytes
from kamerton_canonical.runner.protocol.request_records import parse_request
from kamerton_python_shared.runner.session_wire import SessionError, SessionOpen
from kamerton_python_test_support.session_sync_control import (
    HeldSyncGate,
    run_held_session_control,
)

from kamerton_triton._internal import forward_runtime, torch_backend
from kamerton_triton._internal.optimizer_step_adapter import TorchOptimizerStepDeviceOperations
from kamerton_triton.configuration import (
    NumericDataType,
    OptimizerVariant,
    plan_parameter_shapes,
)
from kamerton_triton.data_type import TensorView
from kamerton_triton.optimizer.errors import OptimizerStateError, OptimizerStateErrorCode
from kamerton_triton.runner import ordinary_session
from kamerton_triton.runner._ordinary_admission import admit_forward
from kamerton_triton.runner._ordinary_publication import ForwardPublication
from kamerton_triton.runner.graph._forward_sequence import execute_forward_sequence
from kamerton_triton.runner.graph.ordinary_forward import _outputs
from kamerton_triton.runner.training import optimizer_step
from kamerton_triton.runner.training._train_sequence_admission import admit_train
from kamerton_triton.runner.training._train_sequence_execution import execute_training_sequence
from kamerton_triton.runner.training._train_sequence_inputs import authenticate_train_sequence
from tests.engine.graph.engine_graph_test_support import admit, install_graph_boundary
from tests.optimizer.optimizer_program_adapter_test_support import (
    FakeProgramModule,
    install_program_boundary,
    launched_tensor,
)
from tests.runner.ordinary.forward.test_forward_sequence_native_contract import _document
from tests.runner.ordinary.train.ordinary_train_sequence_test_support import (
    synthetic_producer_facts,
)
from tests.runner.ordinary.train.test_ordinary_train_sequence_contract import (
    _prepared_training_documents,
)

_NONCE = "0123456789abcdef0123456789abcdef"


@pytest.mark.parametrize(
    ("maximum", "counts"),
    (
        pytest.param(7, (1, 2, 4), id="ranges-reach-the-control-maximum"),
        pytest.param(2_147_483_647, (1, 2, 2), id="ranges-stay-below-the-largest-maximum"),
    ),
)
def test_should_publish_ordinary_prediction_bytes_when_session_work_is_split(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, maximum: int, counts: tuple[int, ...]
) -> None:
    # Given: Existing admitted BF16 fixture with real native owners and replaced GPU seams.
    install_graph_boundary(monkeypatch)
    anchor = admit(torch.zeros((1,), dtype=torch.float32))
    monkeypatch.setattr(forward_runtime, "create_device_anchor", lambda: anchor)
    monkeypatch.setattr(ordinary_session, "_source", lambda _directory: {"test_source": "fixed"})
    document = _document(tmp_path, NumericDataType.BF16, sum(counts))
    request = parse_request(canonical_bytes(document))
    report_path = tmp_path / "outputs/report.json"
    publication = ForwardPublication(request.output_directory, tmp_path, report_path)
    admission = admit_forward(request, tmp_path, publication)
    expected = execute_forward_sequence(request, admission, tmp_path)
    artifacts, _references = _outputs(request, admission, expected)
    # The retained input cycle is fixed; only the authenticated control maximum changes.
    session_document = _document(tmp_path, NumericDataType.BF16, maximum)
    request = parse_request(canonical_bytes(session_document))
    prepared = ordinary_session._prepare(
        "forward", SessionOpen(request.canonical_json, _NONCE, maximum), tmp_path, report_path
    )
    # When: One loaded ordinary operation completes three ranges without publishing between them.
    try:
        assert prepared.completed_work == 0
        with pytest.raises(ValueError, match="complete authenticated"):
            prepared.finish()
        for count in counts:
            prepared.run(count)
        assert not report_path.exists()
        prepared.finish()
    finally:
        prepared.close()
    # Then: The final ordinary output codec sees the same real final prediction.
    assert prepared.completed_work == sum(counts)
    assert all(path.read_bytes() == payload for path, payload in artifacts.items())
    assert json.loads(report_path.read_bytes())["status"] == "success"


def test_should_publish_ordinary_training_bytes_when_session_work_is_split(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: The existing host-receipt fixture with three distinct BF16 pairs and native owners.
    document, _single, _programs = _prepared_training_documents(
        tmp_path, monkeypatch, (NumericDataType.BF16, OptimizerVariant.ADAMW32), False, False
    )
    monkeypatch.setattr(ordinary_session, "_source", lambda _directory: {"test_source": "fixed"})
    # The session reads the same synthetic producer facts that the fixture gives the publication.
    monkeypatch.setattr(ordinary_session, "producer_facts", synthetic_producer_facts)
    request = parse_request(rfc8785.dumps(document))
    report_path = tmp_path / "sequence/report.json"
    publication = ForwardPublication(request.output_directory, tmp_path, report_path)
    admission = admit_train(request, tmp_path, publication)
    inputs = authenticate_train_sequence(request, admission, tmp_path)
    expected, expected_steps = execute_training_sequence(request, admission, inputs)
    prepared = ordinary_session._prepare(
        "train", SessionOpen(request.canonical_json, _NONCE, 3), tmp_path, report_path
    )
    # When: The ordinary training owner advances two ranges and captures only at FINISH.
    try:
        prepared.run(1)
        assert prepared.completed_work == 1 and not report_path.exists()
        prepared.run(2)
        prepared.finish()
    finally:
        prepared.close()
    # Then: All final state bytes and inline transitions equal the finite ordinary operation.
    report = json.loads(report_path.read_bytes())
    assert report["status"] == "success"
    assert report["provenance"]["train_steps"] == expected_steps
    assert all(path.read_bytes() == payload for path, payload in expected.artifacts.items())


def should_route_triton_train_and_forward_failures_when_session_callback_refuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: Real Triton forward and train session openings.
    forward_doc = _document(tmp_path, NumericDataType.BF16, 1)
    forward_req = parse_request(canonical_bytes(forward_doc))
    forward_report = tmp_path / "outputs/forward-failure.json"
    train_doc, _single, _programs = _prepared_training_documents(
        tmp_path, monkeypatch, (NumericDataType.BF16, OptimizerVariant.ADAMW32), False, False
    )
    train_req = parse_request(rfc8785.dumps(train_doc))
    train_report = tmp_path / "sequence/train-failure.json"
    # When: Forward hits a transport SessionError and train hits an OptimizerStateError.
    forward_code = ordinary_session._failure(
        SessionOpen(forward_req.canonical_json, _NONCE, 1),
        tmp_path,
        forward_report,
        SessionError("pipe closed", 4),
    )
    train_code = ordinary_session._failure(
        SessionOpen(train_req.canonical_json, _NONCE, 3),
        tmp_path,
        train_report,
        OptimizerStateError(OptimizerStateErrorCode.INVALID_CONFIGURATION, "bad optimizer"),
    )
    # Then: Each verb routes to its exact Triton failure classifier and writes empty outputs.
    parsed_forward = json.loads(forward_report.read_bytes())
    parsed_train = json.loads(train_report.read_bytes())
    assert forward_code == 4 and parsed_forward["status"] == "io_or_format_error"
    assert parsed_forward["outputs"] == [] and "pipe closed" in parsed_forward["error"]["message"]
    assert train_code == 2 and parsed_train["status"] == "usage_or_configuration_error"
    assert parsed_train["outputs"] == [] and "bad optimizer" in parsed_train["error"]["message"]


class _FiniteRangeFakeProgramModule(FakeProgramModule):
    """Structural double writing valid beta products in (0, 1) and finite moment values."""

    def execute(self, name: str, arguments: tuple[object, ...]) -> None:
        if name == "clear_status":
            launched_tensor(arguments[0]).fill_(0)
            return
        if name == "advance_cohort_products":
            launched_tensor(arguments[2]).fill_(0.5)
            launched_tensor(arguments[3]).fill_(0.5)
            return
        if name == "update_parameter":
            for position in (6, 7, 8):
                launched_tensor(arguments[position]).fill_(0.25)
            return
        super().execute(name, arguments)


def should_hold_run_ack_until_optimizer_stream_sync_completes_when_train_session_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: A Triton train session using real TorchOptimizerStepDeviceOperations and a held sync.
    document, _single, _programs = _prepared_training_documents(
        tmp_path, monkeypatch, (NumericDataType.BF16, OptimizerVariant.ADAMW32), False, False
    )
    monkeypatch.setattr(
        optimizer_step, "TorchOptimizerStepDeviceOperations", TorchOptimizerStepDeviceOperations
    )
    completed = install_program_boundary(monkeypatch, _FiniteRangeFakeProgramModule())
    monkeypatch.setattr(ordinary_session, "_source", lambda _directory: {"test_source": "fixed"})
    monkeypatch.setattr(ordinary_session, "producer_facts", synthetic_producer_facts)
    request = parse_request(rfc8785.dumps(document))
    report_path = tmp_path / "sequence/report.json"
    publication = ForwardPublication(request.output_directory, tmp_path, report_path)
    admission = admit_train(request, tmp_path, publication)
    expected_syncs = 1 + len(plan_parameter_shapes(admission.configuration.model_configuration))
    gate = HeldSyncGate.create()
    held = [False]

    def held_sync(view: TensorView) -> None:
        completed.append(view)
        if len(completed) == expected_syncs and not held[0]:
            held[0] = True
            gate.block_and_run(lambda: None)

    monkeypatch.setattr(torch_backend, "synchronize_current_stream", held_sync)
    # When: serve_session executes RUN(1) while the final optimizer stream sync of step 1 is held.
    ack, finished = run_held_session_control(
        document,
        lambda opening: ordinary_session._prepare("train", opening, tmp_path, report_path),
        gate,
        work_limit=3,
        remaining_runs=(2,),
    )
    # Then: RUN(1) ACK waited for synchronize_current_stream, and all 3 steps completed cleanly.
    assert held == [True] and len(completed) == 3 * expected_syncs
    assert ack["completed_total_work"] == 1 and finished["completed_total_work"] == 3
    report = json.loads(report_path.read_bytes())
    assert report["status"] == "success"
    assert report["provenance"]["update_evidence"]["after"]["update_count"] == "3"
