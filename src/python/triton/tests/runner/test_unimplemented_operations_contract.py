"""Given/When/Then contract for python_triton's honest answer to every PROTOCOL-001 ordinary verb.

Three verb classes: implemented verbs run their routes; every other registered ordinary verb
answers the report-first failed outcome with ``operation_not_implemented`` naming the verb; an
unregistered verb is a usage error (exit 2) without any report. The verb table is bound to the
PROTOCOL-001 decision bytes, so a protocol revision cannot drift past this unit silently.
"""

from __future__ import annotations

import errno
import functools
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Final

import pytest
from kamerton_canonical.runner.protocol.report_records import serialize_report

from kamerton_triton.runner import __main__ as process_entry
from kamerton_triton.runner.capabilities.ordinary_capabilities import (
    CAPABILITIES_VERB,
    execute_capabilities,
)
from kamerton_triton.runner.graph.ordinary_cache_consumer import execute_cache_consumer
from kamerton_triton.runner.graph.ordinary_forward import (
    execute_ordinary_backward,
    execute_ordinary_forward,
)
from kamerton_triton.runner.ordinary_init import execute_ordinary_init
from kamerton_triton.runner.reset.reset_neurons import execute_reset_neurons
from kamerton_triton.runner.training.ordinary_apply_optimizer import (
    execute_ordinary_apply_optimizer,
)
from kamerton_triton.runner.training.ordinary_train import execute_ordinary_train
from kamerton_triton.runner.training.ordinary_train_step import execute_ordinary_train_step
from kamerton_triton.runner.unimplemented_operations import (
    PROTOCOL_ORDINARY_VERBS,
    execute_unimplemented_operation,
)
from tests.runner.capabilities.capability_test_support import capabilities_request
from tests.runner.ordinary.forward.ordinary_forward_test_support import request_document

_PROTOCOL_DECISION: Final = Path(__file__).resolve().parents[5] / "spec/decisions/PROTOCOL-001.json"
# The first unit's implemented scope, stated explicitly as the contract under test.
_IMPLEMENTED: Final = {
    "init": execute_ordinary_init,
    CAPABILITIES_VERB: execute_capabilities,
    "forward": execute_ordinary_forward,
    "backward": execute_ordinary_backward,
    "backward-from-cache": execute_cache_consumer,
    "dump-activations": execute_cache_consumer,
    "reset-neurons": execute_reset_neurons,
    "train-step": execute_ordinary_train_step,
    "train": execute_ordinary_train,
    "apply-optimizer": execute_ordinary_apply_optimizer,
}
_UNIMPLEMENTED: Final = tuple(verb for verb in PROTOCOL_ORDINARY_VERBS if verb not in _IMPLEMENTED)


def _write_request(directory: Path, verb: str) -> bytes:
    document = dict(request_document(directory), verb=verb, request_id=f"unimplemented-{verb}")
    payload = json.dumps(document).encode()
    (directory / "request.json").write_bytes(payload)
    return payload


def _run(directory: Path, verb: str) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "kamerton_triton.runner",
            verb,
            "--request",
            str(directory / "request.json"),
            "--report",
            str(directory / "outputs/report.json"),
        ],
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
        capture_output=True,
        timeout=45,
        check=False,
    )


class WhenTheOrdinaryVerbTableIsComparedWithProtocol:
    def should_equal_the_decision_verbs_when_the_protected_bytes_are_read(self) -> None:
        # Given: the candidate's installed PROTOCOL-001 ordinary verb table.
        decision = json.loads(_PROTOCOL_DECISION.read_bytes())

        # When: its ordinary verb list is compared with the engine's dispatch table source
        verbs = decision["normative_value"]["ordinary_verbs"]

        # Then: the engine answers exactly the registered verbs, in contract order
        assert tuple(verbs) == PROTOCOL_ORDINARY_VERBS
        assert len(PROTOCOL_ORDINARY_VERBS) == 12


class WhenTheProcessDispatchTableIsBuilt:
    def should_route_each_verb_class_to_its_own_answer(self) -> None:
        # Given: the process entry's registered verbs and its request-directory dispatch table
        registered, executors = process_entry._REGISTERED_VERBS, process_entry._EXECUTORS

        # When: each table executor is classified
        refused = {
            verb
            for verb, executor in executors.items()
            if isinstance(executor, functools.partial)
            and executor.func is execute_unimplemented_operation
            and executor.keywords == {"verb": verb}
        }

        # Then: capabilities has its own entry; implemented verbs run their routes and every
        # other registered verb refuses; nothing else is dispatched
        assert registered == set(PROTOCOL_ORDINARY_VERBS)
        assert set(executors) == registered - {CAPABILITIES_VERB}
        assert all(
            executors[verb] is route for verb, route in _IMPLEMENTED.items() if verb in executors
        )
        assert refused == set(_UNIMPLEMENTED)

    def should_hand_capabilities_its_request_file_name_when_the_verb_is_dispatched(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a complete capabilities envelope and a recorder at the admitted route seam.
        payload = json.dumps(capabilities_request(tmp_path)).encode("utf-8")
        calls: list[tuple[bytes, Path, Path, str]] = []
        answer = object()

        def record(
            payload: bytes, directory: Path, report_path: Path, *, request_file_name: str
        ) -> object:
            calls.append((payload, directory, report_path, request_file_name))
            return answer

        monkeypatch.setattr(process_entry, "execute_capabilities", record)

        # When: the process entry dispatches one capabilities request file
        result = process_entry._execute(
            CAPABILITIES_VERB, payload, tmp_path / "probe-request.json", tmp_path / "report.json"
        )

        # Then: the route receives the request directory and the plain request file name
        assert result is answer
        assert calls == [(payload, tmp_path, tmp_path / "report.json", "probe-request.json")]


class WhenARegisteredVerbIsNotImplemented:
    @pytest.mark.parametrize(
        "verb",
        (
            pytest.param("inspect", id="inspect"),
            pytest.param("selftest", id="selftest"),
        ),
    )
    def should_publish_operation_not_implemented_when_the_native_route_is_reached(
        self, tmp_path: Path, verb: str
    ) -> None:
        # Given: one well-formed envelope for a registered verb outside the implemented scope
        payload = _write_request(tmp_path, verb)

        # When: the language-native unimplemented route answers it
        report = execute_unimplemented_operation(
            payload, tmp_path, tmp_path / "outputs/report.json", verb=verb
        )

        # Then: the report is the failed, predicate-free outcome naming exactly this verb
        assert (report.status, report.exit_code) == ("failed", 1)
        assert report.error is not None and report.error.reason_code == "operation_not_implemented"
        assert report.error.reached_route == verb and report.refusal is None
        assert report.outputs == () and report.capabilities is None
        assert [path.name for path in (tmp_path / "outputs").iterdir()] == ["report.json"]

    @pytest.mark.parametrize(
        "verb",
        (
            pytest.param("inspect", id="inspect"),
            pytest.param("selftest", id="selftest"),
        ),
    )
    def should_answer_exit_one_with_the_native_report_bytes_when_the_process_runs(
        self, tmp_path: Path, verb: str
    ) -> None:
        # Given: byte-identical requests for the process adapter and the native route
        process_directory, native_directory = tmp_path / "process", tmp_path / "native"
        process_directory.mkdir()
        native_directory.mkdir()
        _write_request(process_directory, verb)
        payload = _write_request(native_directory, verb)

        # When: the process entry and the native route answer the same registered verb
        result = _run(process_directory, verb)
        native = execute_unimplemented_operation(
            payload, native_directory, native_directory / "outputs/report.json", verb=verb
        )

        # Then: exit 1, silent streams and byte-identical reports; never a crash or a refusal
        assert (result.returncode, result.stdout, result.stderr) == (1, b"", b"")
        report_bytes = (process_directory / "outputs/report.json").read_bytes()
        assert report_bytes == serialize_report(native)
        assert json.loads(report_bytes)["error"]["reached_route"] == verb


class WhenACommandIsNotARegisteredVerb:
    @pytest.mark.parametrize(
        "verb",
        [
            pytest.param("unknown-verb-a", id="unknown_verb_a"),
            pytest.param("unknown-verb-b", id="unknown_verb_b"),
            pytest.param("unknown-compound-verb", id="unknown_compound_verb"),
            pytest.param("dump-weights", id="dump_weights"),
            pytest.param("dump-gradients", id="dump_gradients"),
            pytest.param("train-steps", id="near_miss_spelling"),
        ],
    )
    def should_answer_usage_without_a_report_when_the_verb_is_unregistered(
        self, tmp_path: Path, verb: str
    ) -> None:
        # Given: a verb PROTOCOL-001 does not register
        _write_request(tmp_path, verb)

        # When: the process entry parses its argument vector
        result = _run(tmp_path, verb)

        # Then: this is caller usage, never an unimplemented registered operation
        assert result.returncode == 2 and result.stdout == b""
        assert not (tmp_path / "outputs/report.json").exists()

    def should_refuse_to_label_an_unregistered_verb_unimplemented_when_called_natively(
        self, tmp_path: Path
    ) -> None:
        # Given: a native call that names a verb outside the registered table
        payload = _write_request(tmp_path, "dump-weights")

        # When: the unimplemented route is asked to answer it
        with pytest.raises(ValueError, match="unregistered verb") as refused:
            execute_unimplemented_operation(
                payload, tmp_path, tmp_path / "outputs/report.json", verb="dump-weights"
            )

        # Then: no report is published, because an unregistered verb is a usage error
        assert refused.value.args
        assert not (tmp_path / "outputs").exists()


class WhenRequestFilesViolateBoundedRegularRules:
    def should_refuse_symlink_fifo_and_oversize_requests_over_cli(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        # Given: a symlink, a FIFO, and an oversize sparse file beside a Triton CLI invocation.
        regular = tmp_path / "base.json"
        regular.write_bytes(b"{}")
        symlink_path = tmp_path / "link.json"
        symlink_path.symlink_to(regular)
        fifo_path = tmp_path / "pipe.json"
        os.mkfifo(fifo_path)
        oversize_path = tmp_path / "large.json"
        with oversize_path.open("wb") as handle:
            handle.truncate(process_entry._MAXIMUM_REQUEST_BYTES + 1)

        # When: Triton's CLI entrypoint attempts to read each disallowed request path.
        cases = (
            (symlink_path, tmp_path / "out-link/report.json", os.strerror(errno.ELOOP)),
            (fifo_path, tmp_path / "out-fifo/report.json", "request is not a bounded regular file"),
            (
                oversize_path,
                tmp_path / "out-large/report.json",
                "request is not a bounded regular file",
            ),
        )
        outcomes = []
        for request_path, report_path, expected in cases:
            code = process_entry.main(
                ["inspect", "--request", str(request_path), "--report", str(report_path)]
            )
            streams = capsys.readouterr()
            outcomes.append((code, streams, report_path, expected))

        # Then: every disallowed path fails with exit 4, exact stderr text, and no report.
        for code, streams, report_path, expected in outcomes:
            assert code == 4 and streams.out == "" and not report_path.exists()
            assert expected in streams.err
