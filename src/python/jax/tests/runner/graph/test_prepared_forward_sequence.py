"""Prepared BF16 forward ranges with explicit CPU standing, not GPU qualification."""

import json
from pathlib import Path
from typing import Never

import numpy as np
import pytest
import rfc8785
from kamerton_canonical.runner.protocol.request_records import ParsedRequest, parse_request
from kamerton_python_shared.graph.forward_sequence import (
    execute_completed_forwards,
    execute_forward_range,
)

from kamerton_jax._internal import jax_backend
from kamerton_jax.data_type import TensorView
from kamerton_jax.engine.prediction.prediction_owner import ResidentPredictionOwner
from kamerton_jax.runner._ordinary_admission import OrdinaryAdmission
from kamerton_jax.runner._ordinary_graph import admit_graph
from kamerton_jax.runner._ordinary_publication import OrdinaryPublication
from kamerton_jax.runner.graph import forward_sequence_execution
from kamerton_jax.runner.graph.forward_sequence_execution import PreparedForwardSequence
from kamerton_jax.runner.graph.ordinary_forward import _prediction_payloads
from runner.graph.test_current_ordinary_graph import _graph_document, _standing
from runner.training.test_current_ordinary_training import _put, _source


@pytest.fixture
def admitted_forward(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[ParsedRequest, OrdinaryAdmission, Path]:
    """Reuse current input encoders and graph admission, with two distinct input identities."""
    _standing(monkeypatch)
    document = _graph_document(tmp_path, "forward", None, "bf16")
    document["inputs"] = document["inputs"][:1]
    for ordinal, value in enumerate((0.25, 0.5)):
        name = f"step_{ordinal:08d}_input"
        document["inputs"].append(_source(tmp_path, name, "input", "mean_squared_error", value))
    document["inputs"].append(
        _put(
            tmp_path,
            "forward_sequence_control",
            rfc8785.dumps({"schema": "kamerton.forward-sequence-control/v1", "forward_count": 5}),
            (document["contract_id"], "application/json"),
        )
    )
    request = parse_request(json.dumps(document).encode())
    publication = OrdinaryPublication(
        request.output_directory, tmp_path, tmp_path / "graph-outputs/report.json"
    )
    return request, admit_graph(request, tmp_path, publication, "forward"), tmp_path


class WhenPreparedForwardRetainsFixedWeights:
    def should_finish_a_positive_session_prefix_without_allocating_the_declared_maximum(
        self,
        admitted_forward: tuple[ParsedRequest, OrdinaryAdmission, Path],
    ) -> None:
        # Given: One fixed two-input cycle and the forward session safety maximum.
        original, _admission, directory = admitted_forward
        count = 2_147_483_647
        document = json.loads(original.canonical_json)
        control = _put(
            directory,
            "forward_sequence_control",
            rfc8785.dumps(
                {"schema": "kamerton.forward-sequence-control/v1", "forward_count": count}
            ),
            (document["contract_id"], "application/json"),
        )
        document["inputs"] = [
            control if source["name"] == "forward_sequence_control" else source
            for source in document["inputs"]
        ]
        request = parse_request(rfc8785.dumps(document))
        publication = OrdinaryPublication(
            request.output_directory, directory, directory / "graph-outputs/report.json"
        )
        admission = admit_graph(request, directory, publication, "forward")
        # When: OPEN preparation retains K tensors, completes one real forward, and finishes.
        with PreparedForwardSequence(request, admission, directory, session=True) as prepared:
            assert prepared.work_limit == count and prepared.completed_work == 0
            assert len(prepared._inputs) == 2
            assert prepared._owner.completed_forward_count == 0
            with pytest.raises(ValueError, match="complete authenticated"):
                prepared.finish_session()
            prepared.run(1)
            output = prepared.finish_session()
            # Then: the session finishes one real forward without allocating the declared maximum.
            assert output is not None and prepared.completed_work == 1
            with pytest.raises(RuntimeError, match="finalized"):
                prepared.finish_session()

    def should_match_finite_bf16_execution_with_absolute_input_and_completion_cursors(
        self,
        admitted_forward: tuple[ParsedRequest, OrdinaryAdmission, Path],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: the existing finite cycle and an observer of actual device input values.
        request, admission, directory = admitted_forward
        expected = forward_sequence_execution.execute_forward_sequence(*admitted_forward)
        seen: list[float] = []
        original = ResidentPredictionOwner.predict

        def predict(owner: ResidentPredictionOwner, batch: TensorView) -> TensorView:
            seen.append(float(np.asarray(jax_backend.logical_array(batch))[0, 0]))
            return original(owner, batch)

        monkeypatch.setattr(ResidentPredictionOwner, "predict", predict)
        # When: the same admitted total is completed in chunks smaller than its input cycle.
        with PreparedForwardSequence(request, admission, directory) as prepared:
            generation = prepared._owner._generation
            for count, total in ((1, 1), (1, 2), (3, 5)):
                prepared.run(count)
                assert prepared._owner.completed_forward_count == total
                assert prepared._owner._generation == generation
            actual = prepared.finish()
        # Then: cycling never restarts, and the final stored output matches the finite path.
        assert seen == [0.25, 0.5, 0.25, 0.5, 0.25]
        assert _prediction_payloads(admission.configuration, actual, None) == _prediction_payloads(
            admission.configuration, expected, None
        )

    def should_refuse_early_result_overrun_and_reuse_after_finalization_or_close(
        self, admitted_forward: tuple[ParsedRequest, OrdinaryAdmission, Path]
    ) -> None:
        # Given: a cycle with its original authenticated allowance, below the global cap.
        with PreparedForwardSequence(*admitted_forward) as prepared:
            # When: a caller attempts to finish early or bypass the original total.
            with pytest.raises(ValueError, match="complete authenticated"):
                prepared.finish()
            for count in (0, True, prepared.work_limit + 1):
                with pytest.raises(ValueError, match="remaining authenticated"):
                    prepared.run(count)
            prepared.run(prepared.work_limit)
            prepared.finish()
            # Then: finalization is terminal, and close does not permit another cycle.
            with pytest.raises(RuntimeError, match="finalized"):
                prepared.run(1)
            with pytest.raises(RuntimeError, match="finalized"):
                prepared.finish()
        with pytest.raises(RuntimeError, match="closed"):
            prepared.run(1)

    def should_close_and_refuse_retry_after_a_partial_range_failure(
        self,
        admitted_forward: tuple[ParsedRequest, OrdinaryAdmission, Path],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: actual first-forward completion, then a failure during the same range.
        original = ResidentPredictionOwner.predict
        attempted = 0

        def predict(owner: ResidentPredictionOwner, batch: TensorView) -> TensorView:
            nonlocal attempted
            attempted += 1
            if attempted == 2:
                raise RuntimeError("planted second-forward failure")
            return original(owner, batch)

        monkeypatch.setattr(ResidentPredictionOwner, "predict", predict)
        # When: a multi-forward range cannot complete.
        with PreparedForwardSequence(*admitted_forward) as prepared:
            with pytest.raises(RuntimeError, match="second-forward"):
                prepared.run(3)
            # Then: the partial attempt cannot be retried, captured or kept resident.
            with pytest.raises(RuntimeError, match="closed"):
                prepared.run(1)
            with pytest.raises(RuntimeError, match="closed"):
                prepared.finish()
            with pytest.raises(RuntimeError, match="closed"):
                prepared._owner.__enter__()
        assert attempted == 2

    def should_close_the_prediction_owner_when_input_binding_fails_during_preparation(
        self,
        admitted_forward: tuple[ParsedRequest, OrdinaryAdmission, Path],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: a real loaded owner and a planted binding failure after owner entry.
        closed: list[ResidentPredictionOwner] = []
        original = ResidentPredictionOwner.close

        def close(owner: ResidentPredictionOwner) -> None:
            original(owner)
            closed.append(owner)

        def failed_binding(*_arguments: object) -> Never:
            raise RuntimeError("planted input-binding failure")

        monkeypatch.setattr(ResidentPredictionOwner, "close", close)
        monkeypatch.setattr(forward_sequence_execution, "bind_record", failed_binding)
        # When: preparation fails before a caller can enter its context.
        with pytest.raises(RuntimeError, match="input-binding"):
            PreparedForwardSequence(*admitted_forward)
        # Then: cleanup was performed despite the constructor failure.
        assert len(closed) == 1
        with pytest.raises(RuntimeError, match="closed"):
            closed[0].__enter__()


class WhenTheSharedForwardRangeChecksAbsoluteWork:
    def should_allow_a_short_chunk_and_keep_its_absolute_input_ordinal(self) -> None:
        # Given: two inputs and two previously completed calls.
        seen: list[tuple[str, int]] = []

        def predict(batch: str, ordinal: int) -> str:
            seen.append((batch, ordinal))
            return batch

        # When: one call, shorter than the distinct-input cycle, continues the range.
        result = execute_forward_range(("first", "second"), 3, 1, predict, lambda: 4)
        # Then: both the selected input and callback ordinal are absolute.
        assert result == "second" and seen == [("second", 3)]

    @pytest.mark.parametrize(
        "start,count",
        (
            pytest.param(-1, 1, id="negative-start"),
            pytest.param(True, 1, id="bool-start"),
            pytest.param(0, True, id="bool-count"),
            pytest.param(0, 0, id="zero-count"),
            pytest.param(4096, 1, id="start-above-limit"),
        ),
    )
    def should_refuse_invalid_ranges_before_executing(self, start: int, count: int) -> None:
        # Given: a callback that must not run for invalid work.
        def predict(_batch: str, _ordinal: int) -> Never:
            pytest.fail("invalid range executed work")

        # When: an invalid range is requested.
        with pytest.raises(ValueError, match="forward range") as caught:
            execute_forward_range(("input",), start, count, predict, lambda: 0)
        # Then: exact integer bounds are checked before the callback.
        assert "forward range" in str(caught.value)

    def should_refuse_a_chunk_relative_completion_counter(self) -> None:
        # Given: an absolute range whose forged witness restarts at one.
        # When: the range checks the cumulative completion witness.
        with pytest.raises(RuntimeError) as caught:
            execute_forward_range(("input",), 3, 1, lambda batch, _ordinal: batch, lambda: 1)
        # Then: a completed call cannot acknowledge the wrong cumulative total.
        assert "completion count" in str(caught.value)

    def should_preserve_full_sequence_admission_and_refuse_empty_range_inputs(self) -> None:
        # Given: a full call shorter than its cycle, or a range with no input.
        # When: both invalid invocations are admitted.
        with pytest.raises(ValueError, match="integer K") as full_caught:
            execute_completed_forwards(("first", "second"), 1, lambda batch, _: batch, lambda: 1)
        with pytest.raises(ValueError, match="forward range") as range_caught:
            execute_forward_range((), 0, 1, lambda batch, _: batch, lambda: 1)
        # Then: the original full-call rule stays distinct from valid short chunks.
        assert "integer K" in str(full_caught.value)
        assert "forward range" in str(range_caught.value)
