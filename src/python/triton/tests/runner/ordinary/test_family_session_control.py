"""Loaded-operation callbacks prove prefix control and report-last session ordering."""

import hashlib
import json
from io import BytesIO
from pathlib import Path
from typing import BinaryIO, cast
from unittest.mock import Mock

import pytest
import rfc8785
from kamerton_python_shared.graph.forward_sequence import (
    ForwardExecutionCallbacks,
    PreparedForwardRanges,
    execute_training_range,
    parse_forward_count,
)
from kamerton_python_shared.runner import ordinary_session as family_session
from kamerton_python_shared.runner.ordinary_session import (
    BoundSession,
    SessionControl,
    serve_session,
)
from kamerton_python_shared.runner.session_wire import (
    SessionCommand,
    SessionError,
    SessionOpen,
    read_frame,
)

from tests.runner.ordinary.session_test_support import (
    REQUEST,
    SESSION_ID,
    PreparedOperation,
    session_input,
)


class WhenPreparedTrainingRangesAdvance:
    def should_keep_absolute_ordinals_without_releasing_successful_work(self) -> None:
        # Given: A previously completed two-batch prefix and two remaining batches.
        advance, close = Mock(), Mock()
        # When: The remaining admitted range executes.
        execute_training_range(2, 2, 4, advance, close)
        # Then: Only the admitted absolute ordinals execute; the native owner remains resident.
        assert [call.args[0] for call in advance.call_args_list] == [2, 3]
        close.assert_not_called()

    @pytest.mark.parametrize("count", [0, True, 3], ids=["zero", "boolean-true", "oversize"])
    def should_refuse_invalid_counts_before_work_or_release(self, count: int) -> None:
        # Given: A two-batch remaining allowance and a nonpositive/boolean/oversize request.
        advance, close = Mock(), Mock()
        # When: execute_training_range validates the requested batch count.
        with pytest.raises(ValueError, match="remaining admitted batches"):
            execute_training_range(2, count, 4, advance, close)
        # Then: Validation never changes or retires the already-loaded native state.
        advance.assert_not_called()
        close.assert_not_called()

    def should_close_and_reraise_base_exceptions_before_another_ordinal(self) -> None:
        # Given: The first native batch fails outside the ordinary Exception hierarchy.
        error = KeyboardInterrupt("TEST_ONLY native interruption")
        advance, close = Mock(side_effect=error), Mock()
        # When: execute_training_range invokes the failing batch callback.
        with pytest.raises(KeyboardInterrupt) as caught:
            execute_training_range(2, 2, 4, advance, close)
        # Then: Exactly one release occurs and the original failure is preserved.
        assert caught.value is error
        advance.assert_called_once_with(2)
        close.assert_called_once_with()


class WhenSessionOpeningIsAuthenticated:
    def should_keep_the_parsed_request_and_engine_error_factory(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: A labelled parser seam; actual request codec controls remain in their owner tests.
        request, invalid = Mock(verb="forward"), Mock(return_value=ValueError("wrong verb"))
        parser = Mock(return_value=request)
        monkeypatch.setattr(family_session, "parse_request", parser)
        opening = SessionOpen(REQUEST, SESSION_ID, 3)
        assert family_session.parse_session_request(opening, "forward", invalid) is request
        parser.assert_called_once_with(REQUEST)
        invalid.assert_not_called()
        # When: The same parsed request is offered under another ordinary session verb.
        with pytest.raises(ValueError, match="wrong verb") as caught:
            family_session.parse_session_request(opening, "train", invalid)
        # Then: The engine's exact error object/type remains authoritative.
        assert caught.value is invalid.return_value
        invalid.assert_called_once_with("session command differs from the ordinary request verb")

    @pytest.mark.parametrize(
        "error",
        [OSError("io"), ValueError("shape"), RuntimeError("source")],
        ids=["os-error", "value-error", "runtime-error"],
    )
    def should_preserve_source_refusal_cause_and_transport_classification(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, error: Exception
    ) -> None:
        # Given: A source carrier authenticator that refuses before any native preparation.
        authenticate = Mock(side_effect=error)
        monkeypatch.setattr(family_session, "authenticate_session_source", authenticate)
        # When: authenticated_session_source attempts to load the source carrier.
        with pytest.raises(SessionError) as caught:
            family_session.authenticated_session_source(
                lambda: tmp_path, "python_triton", ("owned",), tmp_path
            )
        # Then: Neither the cause nor the full authentication call is replaced with a fallback.
        assert caught.value.exit_code == 4 and caught.value.__cause__ is error
        authenticate.assert_called_once_with(tmp_path, "python_triton", ("owned",), tmp_path)

    def should_classify_root_resolution_failure_before_source_authentication(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        # Given: Repository-root discovery itself refuses inside the original guarded boundary.
        error = OSError("TEST_ONLY root resolution")
        repository_root, authenticate = Mock(side_effect=error), Mock()
        monkeypatch.setattr(family_session, "authenticate_session_source", authenticate)
        # When: authenticated_session_source resolves the repository root.
        with pytest.raises(SessionError) as caught:
            family_session.authenticated_session_source(
                repository_root, "python_triton", ("owned",), tmp_path
            )
        # Then: The same transport classification/cause is retained without source fallback.
        assert caught.value.exit_code == 4 and caught.value.__cause__ is error
        repository_root.assert_called_once_with()
        authenticate.assert_not_called()

    def should_refuse_a_forward_open_above_the_safety_bound(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: An admitted forward verb but a declared maximum above the new session bound.
        parser = Mock(return_value=Mock(verb="forward"))
        invalid = Mock(return_value=ValueError("maximum refused"))
        monkeypatch.setattr(family_session, "parse_request", parser)
        # When: parse_session_request checks the declared forward session maximum.
        with pytest.raises(ValueError, match="maximum refused") as caught:
            family_session.parse_session_request(
                SessionOpen(REQUEST, SESSION_ID, 2_147_483_648), "forward", invalid
            )
        # Then: No alternate bound or silently clamped maximum can enter preparation.
        assert caught.value is invalid.return_value
        invalid.assert_called_once_with("forward session maximum exceeds its safety bound")


class WhenForwardSessionsFinishAtTheirActualPrefix:
    @pytest.mark.parametrize("maximum", [3, 2_147_483_647], ids=["small-limit", "safety-maximum"])
    def should_publish_the_actual_prefix_and_retain_the_declared_maximum(
        self, maximum: int
    ) -> None:
        # Given: A fixed input cycle and a forward-session maximum, not a work allocation.
        prepared, outgoing = PreparedOperation(allow_partial_finish=True), BytesIO()
        prepared.work_limit = maximum
        incoming = session_input(
            ({"kind": "run", "sequence": 1, "work_count": 1}, {"kind": "finish", "sequence": 2}),
            count=maximum,
        )
        # When: The forward session runs one step and finishes early at its actual prefix.
        assert serve_session(incoming, outgoing, prepared.prepare) == 0
        outgoing.seek(0)
        ready, completed, finished = (json.loads(read_frame(outgoing)) for _ in range(3))
        # Then: READY retains the maximum while both completion frames report actual work.
        assert ready["session_work_limit"] == maximum
        assert completed["completed_total_work"] == finished["completed_total_work"] == 1
        assert prepared.events == [("prepare", REQUEST), ("run", 1), "publish", "close"]

    @pytest.mark.parametrize(
        ("commands", "expected_match"),
        [
            (({"kind": "finish", "sequence": 1},), "positive completed prefix"),
            (
                (
                    {"kind": "run", "sequence": 1, "work_count": 1},
                    {"kind": "run", "sequence": 2, "work_count": 3},
                    {"kind": "finish", "sequence": 3},
                ),
                "RUN exceeds",
            ),
            (
                (
                    {"kind": "run", "sequence": 1, "work_count": 1},
                    {"kind": "finish", "sequence": 2},
                    {"kind": "finish", "sequence": 3},
                ),
                "after FINISH",
            ),
        ],
        ids=["zero-work", "overrun-before-finish", "trailing-finish"],
    )
    def should_refuse_invalid_forward_termination_without_publication(
        self, commands: tuple[dict[str, object], ...], expected_match: str
    ) -> None:
        # Given: Invalid termination after an explicitly admitted forward session.
        prepared = PreparedOperation(allow_partial_finish=True)
        # When: serve_session processes the invalid termination sequence.
        with pytest.raises(SessionError, match=expected_match):
            serve_session(session_input(commands), BytesIO(), prepared.prepare)
        # Then: Zero/overrun/trailing work cannot commit an ordinary success report.
        assert "publish" not in prepared.events and prepared.events[-1] == "close"

    def should_refuse_finish_with_outstanding_work_or_after_terminal_completion(self) -> None:
        # Given: A reserved forward RUN that has not yet acknowledged native completion.
        control = SessionControl(SessionOpen(REQUEST, SESSION_ID, 3), allow_partial_finish=True)
        control.accept(SessionCommand("run", 1, 1))
        with pytest.raises(SessionError, match="outstanding"):
            control.accept(SessionCommand("finish", 2))
        # When: Its native completion is acknowledged, one early FINISH is accepted.
        control.completed(1)
        control.accept(SessionCommand("finish", 2))
        # Then: A subsequent FINISH after terminal completion is refused.
        with pytest.raises(SessionError, match="terminal"):
            control.accept(SessionCommand("finish", 3))

    def should_keep_default_training_termination_exact(self) -> None:
        # Given: The default non-forward control has a successful but incomplete prefix.
        control = SessionControl(SessionOpen(REQUEST, SESSION_ID, 3))
        # When: One step completes out of three and FINISH is requested early.
        control.accept(SessionCommand("run", 1, 1))
        control.completed(1)
        # Then: Incomplete default training termination is refused.
        with pytest.raises(SessionError, match="complete authenticated"):
            control.accept(SessionCommand("finish", 2))

    def should_admit_the_safety_maximum_without_work_or_maximum_sized_storage(self) -> None:
        # Given: A canonical maximum control and two fixed input objects.
        maximum = 2_147_483_647
        payload = rfc8785.dumps(
            {"schema": "kamerton.forward-sequence-control/v1", "forward_count": maximum}
        )
        assert parse_forward_count(payload, 2, session=True) == maximum
        with pytest.raises(ValueError, match="4096"):
            parse_forward_count(payload, 2)
        predict, completed, release = Mock(), Mock(), Mock()
        # When: PreparedForwardRanges opens and closes with the safety maximum and no runs.
        with PreparedForwardRanges(
            ("first", "second"),
            maximum,
            ForwardExecutionCallbacks(predict, completed, release),
            session=True,
        ) as prepared:
            assert prepared.work_limit == maximum and prepared.completed_work == 0
            assert len(prepared._inputs) == 2
            predict.assert_not_called()
            completed.assert_not_called()
            with pytest.raises(ValueError, match="complete authenticated"):
                prepared.finish_session()
        # Then: The callback owner releases once without running or allocating maximum storage.
        release.assert_called_once_with()

    def should_complete_an_actual_session_range_beyond_the_one_shot_limit(self) -> None:
        # Given: A small fixed input cycle and a session allowance above the ordinary limit.
        completed = 0

        def predict(_batch: str, ordinal: int) -> int:
            nonlocal completed
            completed += 1
            return ordinal

        # When: PreparedForwardRanges executes 4,097 steps in session mode.
        with PreparedForwardRanges(
            ("fixed",),
            5000,
            ForwardExecutionCallbacks(predict, lambda: completed, lambda: None),
            session=True,
        ) as prepared:
            prepared.run(4097)
            # Then: Only the actual requested work runs, with the same absolute witness join.
            assert prepared.completed_work == completed == 4097
            assert prepared.finish_session() == 4096

    @pytest.mark.parametrize(
        "count",
        [0, True, 2_147_483_648],
        ids=["zero", "boolean-true", "above-safety-max"],
    )
    def should_release_the_same_callback_owner_when_session_construction_refuses(
        self, count: int
    ) -> None:
        # Given: An invalid allowance and a loaded owner whose release must not be lost.
        predict, completed, release = Mock(), Mock(), Mock()
        # When: PreparedForwardRanges validates the invalid session count.
        with pytest.raises(ValueError, match="integer K"):
            PreparedForwardRanges(
                ("fixed",),
                count,
                ForwardExecutionCallbacks(predict, completed, release),
                session=True,
            )
        # Then: Refusal executes no work and releases exactly that owner once.
        release.assert_called_once_with()
        predict.assert_not_called()
        completed.assert_not_called()

    def should_drop_callback_references_and_release_once_when_closed_again(self) -> None:
        # Given: A loaded owner retained only by the shared operation's execution callbacks.
        release = Mock()
        callbacks: ForwardExecutionCallbacks[str, str] = ForwardExecutionCallbacks(
            lambda batch, _ordinal: batch, lambda: 1, release
        )
        prepared = PreparedForwardRanges(("fixed",), 1, callbacks)
        # When: One step completes and close is called twice.
        prepared.run(1)
        prepared.close()
        prepared.close()
        # Then: Idempotent close drops the result, inputs and complete callback owner together.
        assert prepared._execution is None and prepared._inputs == () and prepared._result is None
        release.assert_called_once_with()


class WhenSessionWorkIsSplit:
    def should_prepare_once_and_publish_only_after_the_complete_prefix(self) -> None:
        # Given: One ordinary operation with an EMPTY and two ordered execution ranges.
        prepared, outgoing = PreparedOperation(), BytesIO()
        incoming = session_input(
            (
                {"kind": "empty", "sequence": 1},
                {"kind": "run", "sequence": 2, "work_count": 1},
                {"kind": "run", "sequence": 3, "work_count": 2},
                {"kind": "finish", "sequence": 4},
            )
        )
        # When: The shared loop serves the complete ordinary prefix.
        serve_session(incoming, outgoing, prepared.prepare)
        outgoing.seek(0)
        frames = [json.loads(read_frame(outgoing)) for _ in range(5)]
        # Then: One loaded lifetime and actual cumulative completions precede one final commit.
        assert prepared.events == [("prepare", REQUEST), ("run", 1), ("run", 2), "publish", "close"]
        assert [frame["kind"] for frame in frames] == [
            "ready",
            "empty",
            "completed",
            "completed",
            "finished",
        ]
        assert frames[2]["completed_total_work"] == 1
        assert frames[3]["completed_total_work"] == frames[4]["completed_total_work"] == 3
        assert frames[0]["source_binding"] == prepared.source_binding

    @pytest.mark.parametrize(
        "commands",
        (
            pytest.param(({"kind": "finish", "sequence": 1},), id="early-finish"),
            pytest.param(({"kind": "run", "sequence": 2, "work_count": 1},), id="skipped-sequence"),
            pytest.param(({"kind": "run", "sequence": 1, "work_count": 4},), id="over-budget"),
            pytest.param(
                ({"kind": "empty", "sequence": 1}, {"kind": "empty", "sequence": 1}),
                id="replayed-command",
            ),
        ),
    )
    def should_close_without_work_or_publication_when_controls_are_invalid(
        self, commands: tuple[dict[str, object], ...]
    ) -> None:
        # Given: Invalid prefix controls after a successfully prepared ordinary operation.
        prepared = PreparedOperation()
        # When: The session receives the invalid control sequence.
        with pytest.raises(SessionError) as failure:
            serve_session(session_input(commands), BytesIO(), prepared.prepare)
        # Then: No numerical call or terminal output was fabricated.
        assert failure.value.exit_code == 2
        assert prepared.events == [("prepare", REQUEST), "close"]

    @pytest.mark.parametrize(
        "delta",
        (pytest.param(-1, id="short-completion"), pytest.param(1, id="extra-completion")),
    )
    def should_withhold_acknowledgement_when_owner_completion_differs(self, delta: int) -> None:
        # Given: A planted owner with missing or extra actual completion.
        prepared, outgoing = PreparedOperation(completion_delta=delta), BytesIO()
        incoming = session_input(({"kind": "run", "sequence": 1, "work_count": 1},))
        # When: The owner returns its incorrect completion witness.
        with pytest.raises(SessionError) as failure:
            serve_session(incoming, outgoing, prepared.prepare)
        outgoing.seek(0)
        # Then: Only READY exists, the operation closes, and publication cannot occur.
        assert json.loads(read_frame(outgoing))["kind"] == "ready"
        assert outgoing.read() == b"" and failure.value.exit_code == 4
        assert prepared.events == [("prepare", REQUEST), ("run", 1), "close"]


class WhenExecutionFails:
    def should_poison_outstanding_work_before_an_engine_call_can_retry(self) -> None:
        # Given: A control state with one reserved RUN whose engine did not complete.
        control = SessionControl(SessionOpen(REQUEST, SESSION_ID, 3))
        control.accept(SessionCommand("run", 1, 1))
        # When: A caller attempts to advance or retry that outstanding operation.
        with pytest.raises(SessionError):
            control.accept(SessionCommand("run", 2, 1))
        # Then: Missing work never becomes a successful acknowledgement or reclaimed prefix.
        with pytest.raises(SessionError):
            control.completed(0)

    def should_release_loaded_resources_when_engine_execution_raises(self) -> None:
        # Given: An engine callback that fails rather than completing requested work.
        prepared = PreparedOperation(failing=True)
        incoming = session_input(({"kind": "run", "sequence": 1, "work_count": 1},))
        # When: The ordinary engine exception escapes to its native failure publisher.
        with pytest.raises(RuntimeError, match="engine step failed"):
            serve_session(incoming, BytesIO(), prepared.prepare)
        # Then: The shared adapter closes once and never commits success.
        assert prepared.events == [("prepare", REQUEST), ("run", 1), "close"]

    def should_keep_the_committed_report_when_the_finished_acknowledgement_fails(self) -> None:
        # Given: Successful work/publication followed by failure writing the terminal frame.
        prepared, storage = PreparedOperation(), BytesIO()
        writer, failure = Mock(spec=BytesIO), Mock(return_value=4)
        calls = 0

        def write(payload: bytes) -> int:
            nonlocal calls
            calls += 1
            if calls == 3:
                raise OSError("terminal pipe closed")
            return storage.write(payload)

        writer.write.side_effect = write
        incoming = session_input(
            (
                {"kind": "run", "sequence": 1, "work_count": 3},
                {"kind": "finish", "sequence": 2},
            )
        )
        # When: FINISH has committed, but its acknowledgement cannot be transferred.
        with pytest.raises(SessionError) as refused:
            serve_session(incoming, cast(BinaryIO, writer), prepared.prepare, failure)
        # Then: The valid report is not overwritten by an attempted failure publication.
        assert refused.value.exit_code == 4
        assert prepared.events == [("prepare", REQUEST), ("run", 3), "publish", "close"]
        failure.assert_not_called()


class WhenTheNativePublisherIsBound:
    @pytest.mark.parametrize("prefix", [False, True], ids=["full-finish", "prefix-finalize"])
    def should_bind_the_actual_committed_report_after_final_source_authentication(
        self, tmp_path: Path, prefix: bool
    ) -> None:
        # Given: A native operation and publisher returning a real canonical committed file.
        operation = Mock()
        operation.finish.return_value = "native-output"
        source: dict[str, object] = {"source_tree": "a" * 40}
        report = tmp_path / "report.json"
        payload = rfc8785.dumps({"status": "success"})

        def publish(result: str) -> None:
            assert result == "native-output"
            report.write_bytes(payload)

        finalize = Mock(return_value="native-output") if prefix else None
        bound = BoundSession(
            operation, source, lambda: dict(source), publish, report, tmp_path, finalize=finalize
        )
        # When: Final state is captured, actual source is rechecked, and publication completes.
        reference = bound.finish()
        # Then: The report reference authenticates actual committed bytes, not intended metadata.
        assert reference["path"] == "report.json"
        assert reference["sha256"] == hashlib.sha256(report.read_bytes()).hexdigest()
        assert reference["byte_count"] == str(len(payload))
        if finalize is None:
            operation.finish.assert_called_once_with()
        else:
            finalize.assert_called_once_with()
            operation.finish.assert_not_called()

    @pytest.mark.parametrize("prefix", [False, True], ids=["full-finish", "prefix-finalize"])
    def should_refuse_publication_when_final_source_differs(
        self, tmp_path: Path, prefix: bool
    ) -> None:
        # Given: A native final capture and source that changed after READY.
        operation, publish = Mock(), Mock()
        bound = BoundSession(
            operation,
            {"source_tree": "a" * 40},
            lambda: {"source_tree": "b" * 40},
            publish,
            tmp_path / "report.json",
            tmp_path,
            finalize=Mock() if prefix else None,
        )
        # When: The shared adapter checks its native-owned source callback before publishing.
        with pytest.raises(SessionError) as failure:
            bound.finish()
        # Then: Changed source cannot produce a successful committed report or FINISHED response.
        assert failure.value.exit_code == 4
        publish.assert_not_called()
        assert not (tmp_path / "report.json").exists()
