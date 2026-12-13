"""Given/When/Then contract: no executor fault leaves a bare process exit.

PROTOCOL-001 operation_failure.report_first_exit_rule: exit 1 means failed only with a valid
status=failed report whose exit_code is 1; a bare non-zero exit is a non-contract crash outcome.
Each case injects one fault into one real seam of one executor, reached after its report
destination is pinned. The process entry (``main``) runs in-process, then the language-native
executor runs with the same fault in a byte-identical request directory
(native_and_process_parity). The CPU boundary doubles of the existing tests only let host stages
reach deeper seams; they are not device evidence.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import pytest

from kamerton_triton._internal.capability_runtime import CapabilityDeviceUnavailableError
from kamerton_triton.data_type import TensorViewError, TensorViewErrorCode
from kamerton_triton.runner import __main__ as process_entry
from kamerton_triton.runner import unimplemented_operations
from kamerton_triton.runner.capabilities import ordinary_capabilities as capabilities
from kamerton_triton.runner.training import ordinary_train_step
from kamerton_triton.runner.unimplemented_operations import PROTOCOL_ORDINARY_VERBS
from tests.runner.capabilities.capability_test_support import (
    capabilities_request,
    install_capability_device_boundary,
)
from tests.runner.ordinary.train.ordinary_train_native_test_support import (
    install_structural_boundary,
    structural_training,
)
from tests.runner.ordinary.train.ordinary_train_step_test_support import training_document
from tests.runner.report.report_first_fault_test_support import (
    _CHATTER_LINES,
    SEAMS,
    SEAMS_BY_LABEL,
    Document,
    ExecutorSeam,
    _chattering_executor,
)
from tests.runner.selftest.parametrized_rows_test_support import parametrized_values


class _InjectedFaultError(Exception):
    """A fault class no executor names, standing for any unforeseen engine defect."""


def _raise(fault: BaseException) -> Callable[..., object]:
    def seam(*_arguments: object, **_keywords: object) -> object:
        raise fault

    return seam


def _prepare(directory: Path, build: Callable[[Path], Document]) -> tuple[Path, bytes]:
    directory.mkdir()
    payload = json.dumps(build(directory)).encode()
    request = directory / "request.json"
    request.write_bytes(payload)
    return request, payload


def _process(verb: str, request: Path) -> int:
    report = request.parent / "outputs/report.json"
    return process_entry.main([verb, "--request", str(request), "--report", str(report)])


def _native(verb: str, payload: bytes, directory: Path) -> None:
    report = directory / "outputs/report.json"
    if verb == "capabilities":
        capabilities.execute_capabilities(
            payload, directory, report, request_file_name="request.json"
        )
    elif verb in process_entry._IMPLEMENTED:
        process_entry._IMPLEMENTED[verb](payload, directory, report)
    else:
        unimplemented_operations.execute_unimplemented_operation(
            payload, directory, report, verb=verb
        )


def _require_report_first(
    returned: int, directory: Path, status: str, exit_code: int, *, message: str | None = None
) -> bytes:
    """The report exists, agrees with the exit, publishes nothing else and names the fault."""

    report_path = directory / "outputs/report.json"
    assert report_path.is_file(), f"bare exit {returned}: no report was published"
    encoded = report_path.read_bytes()
    report = json.loads(encoded)
    assert (report["status"], report["exit_code"], returned) == (status, exit_code, exit_code)
    assert report["outputs"] == [] and report["capabilities"] is None
    assert sorted(path.name for path in report_path.parent.iterdir()) == ["report.json"]
    if status == "capability_refused":
        assert report["error"] is None
        assert report["refusal"]["reason_code"] == "target_identity_not_observed"
    else:
        assert report["refusal"] is None
        assert set(report["error"]) == {"reason_code", "message"}
        assert report["error"]["reason_code"] and report["error"]["message"]
        # The injected message proves the fault reached this seam, not an earlier CPU failure.
        assert message is None or report["error"]["message"] == message
    return encoded


def _answer_both(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, seam: ExecutorSeam, fault: BaseException
) -> tuple[int, Path, Path]:
    process_directory, native_directory = tmp_path / "process", tmp_path / "native"
    request, payload = _prepare(process_directory, seam.build)
    assert _prepare(native_directory, seam.build)[1] == payload
    seam.install(monkeypatch)
    monkeypatch.setattr(seam.module, seam.attribute, _raise(fault))
    returned = _process(seam.verb, request)
    _native(seam.verb, payload, native_directory)
    return returned, process_directory, native_directory


class WhenCapabilitiesDeviceSelectionRaisesATensorViewError:
    def should_publish_a_failed_report_and_never_a_capability_refusal(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: device selection that allocated its anchor but could not admit it as a view
        fault = TensorViewError(TensorViewErrorCode.STRIDES_MISMATCH, "injected anchor fault")
        seam = SEAMS_BY_LABEL["capabilities:select_route_device_anchor"]

        # When: the process entry and the native executor answer the same request
        returned, process_directory, native_directory = _answer_both(
            tmp_path, monkeypatch, seam, fault
        )

        # Then: an engine fault is a failed report (exit 1), not a stable capability fact
        process = _require_report_first(
            returned, process_directory, "failed", 1, message=str(fault)
        )
        assert process == (native_directory / "outputs/report.json").read_bytes()

    @pytest.mark.parametrize(
        "fault_type,status,exit_code",
        (
            pytest.param(
                CapabilityDeviceUnavailableError, "capability_refused", 5, id="typed-absence"
            ),
            pytest.param(RuntimeError, "failed", 1, id="unexpected-same-message"),
        ),
    )
    def should_classify_by_type_when_device_fault_messages_are_identical(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        fault_type: type[RuntimeError],
        status: str,
        exit_code: int,
    ) -> None:
        # Given: typed absence or an unexpected fault with exactly the same message.
        fault = fault_type("the selected ROCm device is unavailable")

        # When: both entries answer
        returned, process_directory, native_directory = _answer_both(
            tmp_path, monkeypatch, SEAMS_BY_LABEL["capabilities:select_route_device_anchor"], fault
        )

        # Then: only actual typed absence refuses; an unexpected failure retains its cause.
        process = _require_report_first(
            returned, process_directory, status, exit_code, message=str(fault)
        )
        assert process == (native_directory / "outputs/report.json").read_bytes()


class WhenTheTrainStepNativeResultHasTheWrongType:
    def should_publish_a_failed_report_instead_of_escaping_as_a_type_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a native boundary whose publication carries a result of the wrong type
        process_directory = tmp_path / "process"
        request, _payload = _prepare(process_directory, training_document)
        install_structural_boundary(monkeypatch)
        monkeypatch.setattr(
            ordinary_train_step,
            "execute_native_training",
            lambda admission, inputs: replace(
                structural_training(admission, inputs), result=cast(Any, object())
            ),
        )

        # When: the real output capture reaches its exact-type check (_train_outputs.py)
        returned = _process("train-step", request)

        # Then: the TypeError is a failed report, with no next-state artifact published
        _require_report_first(
            returned,
            process_directory,
            "failed",
            1,
            message="ordinary train-step requires an exact native TrainingStepResult",
        )


class WhenAnyExecutorSeamFaults:
    @pytest.mark.parametrize(
        "label",
        (
            pytest.param("forward:admit_forward", id="forward:admit_forward"),
            pytest.param("forward:_authenticate_inputs", id="forward:_authenticate_inputs"),
            pytest.param("forward:_execute_native", id="forward:_execute_native"),
            pytest.param("forward:_outputs", id="forward:_outputs"),
            pytest.param("backward:admit_backward", id="backward:admit_backward"),
            pytest.param("backward:_authenticate_inputs", id="backward:_authenticate_inputs"),
            pytest.param(
                "backward:_execute_native_backward", id="backward:_execute_native_backward"
            ),
            pytest.param("backward:backward_payloads", id="backward:backward_payloads"),
            pytest.param("train-step:admit_train_step", id="train-step:admit_train_step"),
            pytest.param(
                "train-step:authenticate_training_inputs",
                id="train-step:authenticate_training_inputs",
            ),
            pytest.param("train-step:producer_facts", id="train-step:producer_facts"),
            pytest.param(
                "train-step:execute_native_training", id="train-step:execute_native_training"
            ),
            pytest.param("train-step:training_outputs", id="train-step:training_outputs"),
            pytest.param("train-step:training_provenance", id="train-step:training_provenance"),
            pytest.param(
                "reset-neurons:admit_reset_neurons", id="reset-neurons:admit_reset_neurons"
            ),
            pytest.param(
                "reset-neurons:authenticate_reset_inputs",
                id="reset-neurons:authenticate_reset_inputs",
            ),
            pytest.param(
                "reset-neurons:execute_native_reset", id="reset-neurons:execute_native_reset"
            ),
            pytest.param("reset-neurons:reset_outputs", id="reset-neurons:reset_outputs"),
            pytest.param("capabilities:_admit", id="capabilities:_admit"),
            pytest.param(
                "capabilities:select_route_device_anchor",
                id="capabilities:select_route_device_anchor",
            ),
            pytest.param(
                "capabilities:observe_capability_runtime_device",
                id="capabilities:observe_capability_runtime_device",
            ),
            pytest.param("capabilities:producer_facts", id="capabilities:producer_facts"),
            pytest.param("capabilities:query_capabilities", id="capabilities:query_capabilities"),
            pytest.param(
                "capabilities:capabilities_document", id="capabilities:capabilities_document"
            ),
            pytest.param("init:admit_initialization", id="init:admit_initialization"),
            pytest.param("init:read_authenticated_artifact", id="init:read_authenticated_artifact"),
            pytest.param("init:decode_initialization_input", id="init:decode_initialization_input"),
            pytest.param(
                "init:execute_native_initialization", id="init:execute_native_initialization"
            ),
            pytest.param("init:output_reference", id="init:output_reference"),
            pytest.param(
                "backward-from-cache:_admit",
                id="backward-from-cache:_admit",
            ),
            pytest.param("apply-optimizer:admit_apply", id="apply-optimizer:admit_apply"),
            pytest.param("train:admit_train", id="train:admit_train"),
            pytest.param("inspect:unimplemented_outcome", id="inspect:unimplemented_outcome"),
            pytest.param(
                "dump-activations:_admit",
                id="dump-activations:_admit",
            ),
            pytest.param("selftest:unimplemented_outcome", id="selftest:unimplemented_outcome"),
        ),
    )
    def should_publish_a_failed_report_from_both_entries(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, label: str
    ) -> None:
        # Given: one seam of one executor raising a fault class no executor names
        seam, fault = SEAMS_BY_LABEL[label], TypeError("injected fault")

        # When: the process entry and the native executor answer identical requests
        returned, process_directory, native_directory = _answer_both(
            tmp_path, monkeypatch, seam, fault
        )

        # Then: a failed report with exit 1 from both entries, byte-identical
        process = _require_report_first(
            returned, process_directory, "failed", 1, message=str(fault)
        )
        assert process == (native_directory / "outputs/report.json").read_bytes()

    @pytest.mark.parametrize(
        "fault",
        (
            pytest.param(TypeError("injected fault"), id="TypeError"),
            pytest.param(KeyError("injected fault"), id="KeyError"),
            pytest.param(AttributeError("injected fault"), id="AttributeError"),
            pytest.param(AssertionError("injected fault"), id="AssertionError"),
            pytest.param(ZeroDivisionError("injected fault"), id="ZeroDivisionError"),
            pytest.param(_InjectedFaultError("injected fault"), id="_InjectedFaultError"),
        ),
    )
    @pytest.mark.parametrize(
        "label",
        (
            pytest.param("forward:_execute_native", id="forward:_execute_native"),
            pytest.param("train-step:training_outputs", id="train-step:training_outputs"),
            pytest.param(
                "reset-neurons:execute_native_reset", id="reset-neurons:execute_native_reset"
            ),
            pytest.param("capabilities:query_capabilities", id="capabilities:query_capabilities"),
            pytest.param(
                "init:execute_native_initialization", id="init:execute_native_initialization"
            ),
        ),
    )
    def should_classify_every_unforeseen_fault_class_as_failed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, label: str, fault: Exception
    ) -> None:
        # Given: a representative seam per executor and one unforeseen exception class
        seam = SEAMS_BY_LABEL[label]

        # When: both entries answer
        returned, process_directory, native_directory = _answer_both(
            tmp_path, monkeypatch, seam, fault
        )

        # Then: report-first failed (exit 1) and native parity
        process = _require_report_first(
            returned, process_directory, "failed", 1, message=str(fault) or type(fault).__name__
        )
        assert process == (native_directory / "outputs/report.json").read_bytes()

    @pytest.mark.parametrize(
        "label",
        (
            pytest.param("forward:_execute_native", id="forward:_execute_native"),
            pytest.param("train-step:training_outputs", id="train-step:training_outputs"),
            pytest.param(
                "reset-neurons:execute_native_reset", id="reset-neurons:execute_native_reset"
            ),
            pytest.param("capabilities:query_capabilities", id="capabilities:query_capabilities"),
            pytest.param(
                "init:execute_native_initialization", id="init:execute_native_initialization"
            ),
        ),
    )
    def should_report_an_input_output_fault_as_exit_four(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, label: str
    ) -> None:
        # Given: an I/O fault at a seam after the report destination is pinned
        seam, fault = SEAMS_BY_LABEL[label], OSError("injected input/output fault")

        # When: both entries answer
        returned, process_directory, native_directory = _answer_both(
            tmp_path, monkeypatch, seam, fault
        )

        # Then: io_or_format_error keeps its exit class and still reports first
        process = _require_report_first(
            returned, process_directory, "io_or_format_error", 4, message=str(fault)
        )
        assert process == (native_directory / "outputs/report.json").read_bytes()

    def should_sweep_exactly_the_seam_table_covering_every_registered_verb(self) -> None:
        # Given: the literal seam rows of the sweep and the seam table
        rows = parametrized_values(self.should_publish_a_failed_report_from_both_entries, "label")

        # When: the rows are resolved to seams
        swept = [SEAMS_BY_LABEL[cast(str, label)] for label in rows]

        # Then: every table seam is swept once, and no registered ordinary verb escapes the sweep
        assert sorted(seam.label for seam in swept) == sorted(SEAMS_BY_LABEL)
        assert len(rows) == len(SEAMS) and {seam.verb for seam in swept} == set(
            PROTOCOL_ORDINARY_VERBS
        )


class WhenTheCapabilitiesEvidenceDestinationAlreadyExists:
    def should_report_the_commit_failure_instead_of_exiting_bare(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a successful structural capabilities answer whose evidence path is occupied
        directory = tmp_path / "process"
        request, _payload = _prepare(directory, capabilities_request)
        install_capability_device_boundary(monkeypatch)
        occupied = directory / "outputs/capability_evidence.json"
        occupied.parent.mkdir()
        occupied.write_bytes(b"prior evidence")

        # When: the create-once commit collides
        report_path = occupied.parent / "r.json"
        returned = process_entry.main(
            ["capabilities", "--request", str(request), "--report", str(report_path)]
        )

        # Then: the prior bytes stay and a report-first io_or_format_error explains the failure
        report = json.loads(report_path.read_bytes())
        assert (report["status"], report["exit_code"], returned) == ("io_or_format_error", 4, 4)
        assert occupied.read_bytes() == b"prior evidence"
        assert sorted(path.name for path in occupied.parent.iterdir()) == [
            "capability_evidence.json",
            "r.json",
        ]


# Stand-in for native engine work: a child process (as a compiler would) and both descriptors write.
class WhenEngineWorkWritesToTheNativeStreams:
    def should_keep_both_protocol_streams_silent_when_the_executor_reports(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
    ) -> None:
        # Given: a registered request whose engine work writes through a child and both descriptors
        request, _payload = _prepare(tmp_path / "process", capabilities_request)
        monkeypatch.setattr(process_entry, "_execute", _chattering_executor(None))

        # When: the process entry answers it
        returned = _process("capabilities", request)

        # Then: the executor's answer stands and nothing reached stdout or stderr
        assert returned == 0
        assert capfd.readouterr() == ("", "")

    def should_re_emit_the_captured_writes_on_stderr_when_engine_work_escapes(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
    ) -> None:
        # Given: the same chattering engine work ending in a fault no executor classifies
        request, _payload = _prepare(tmp_path / "process", capabilities_request)
        monkeypatch.setattr(
            process_entry, "_execute", _chattering_executor(_InjectedFaultError("escaped"))
        )

        # When: the fault escapes the process entry
        with pytest.raises(_InjectedFaultError):
            _process("capabilities", request)

        # Then: the crash keeps every captured line on stderr and stdout stays silent
        captured = capfd.readouterr()
        assert captured.out == ""
        assert sorted(captured.err.splitlines()) == sorted(_CHATTER_LINES)
