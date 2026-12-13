"""Whole-step semantic inventory and selection controls."""

import json
import math
import sys
from dataclasses import asdict, replace
from pathlib import Path
from typing import cast

import pytest
from kamerton_benchmark.hardware_limits.__main__ import main
from kamerton_benchmark.hardware_limits.errors import ConfigurationError
from kamerton_benchmark.hardware_limits.work_model.diagnostic import (
    PointContext,
    derive_hardware_limit_diagnostic,
)
from kamerton_benchmark.hardware_limits.work_model.input_model import parse_model_input
from kamerton_benchmark.hardware_limits.work_model.ladder import MeasuredRung, select_compute_rung
from kamerton_benchmark.hardware_limits.work_model.model_types import (
    GraphShape,
    MatrixFormat,
    StorageWidths,
    TrainingFormats,
    extent,
)
from kamerton_benchmark.hardware_limits.work_model.work_graph import graph_work
from kamerton_benchmark.hardware_limits.work_model.work_optimizer import optimizer_work
from kamerton_benchmark.jsonio import JsonObject


def _formats() -> TrainingFormats:
    matrix = MatrixFormat("fp32", "fp32", "fp32")
    return TrainingFormats(
        matrix, matrix, matrix, StorageWidths(4, 4, 4, 4, 4, 4, 4, 4, 1, 1), "adamw32", False
    )


def _rung() -> MeasuredRung:
    return MeasuredRung(
        "a" * 64,
        "rocblas",
        "b" * 64,
        MatrixFormat("fp32", "fp32", "fp32"),
        (4, 4, 4),
        1e9,
        1e10,
        1 << 30,
        "test-pci-identity",
        power_profile="performance",
        power_policy_sha256="1" * 64,
    )


class TestWhenTheCompleteTrainingWorkIsInventoried:
    def test_should_include_all_phases_when_the_graph_has_two_blocks_and_a_bias(self) -> None:
        # Given: an independently countable model with distinct widths and an output bias.
        shape = GraphShape(3, 4, 5, 2, 2, 3, True)
        expected_parameters, expected_cohorts, expected_decay = 154, 28, 152
        expected_matrix_operations, forward_products, backward_products = 2520, 8, 16
        # When: forward, loss, backward and optimizer work are derived without executing math.
        graph, optimizer = graph_work(shape, _formats()), optimizer_work(shape, _formats())
        # Then: every projection has both gradients, and output bias alone is exempt from decay.
        assert shape.parameter_count == expected_parameters
        assert shape.cohort_count == expected_cohorts
        assert shape.weight_decay_element_count == expected_decay
        assert sum(stage.matrix_operations for stage in graph) == expected_matrix_operations
        assert {stage.phase for stage in (*graph, *optimizer)} == {
            "forward",
            "loss",
            "backward",
            "optimizer",
        }
        assert (
            sum(stage.count for stage in graph if stage.matrix_shape and stage.phase == "forward")
            == forward_products
        )
        assert (
            sum(stage.count for stage in graph if stage.matrix_shape and stage.phase == "backward")
            == backward_products
        )

    def test_should_round_q8_blocks_per_tensor_when_eligible_matrices_have_a_partial_tail(
        self,
    ) -> None:
        # Given: eight eligible 65x65 matrices; norm scales and output bias remain FP32.
        shape = GraphShape(65, 65, 65, 2, 65, 3, True)
        formats = replace(_formats(), optimizer="hybrid_blockwise_adamw8bit")
        # When: the Q8 decode, update and re-encode boundaries are inventoried.
        stages = {stage.name: stage for stage in optimizer_work(shape, formats)}
        # Then: both code arrays, per-tensor tail scales and both actual codebooks are read.
        assert stages["q8_decode"].read_bytes == 2 * 33_800 + 272 * 4 + 512 * 4
        assert stages["q8_decode"].written_bytes == 2 * 33_800 * 4
        assert stages["q8_encode"].written_bytes == 2 * 33_800 + 272 * 4
        assert stages["hybrid_blockwise_adamw8bit"].written_bytes == 3 * 34_060 * 4

    def test_should_count_wide_slots_when_parameters_use_eight_byte_physical_stores(self) -> None:
        # Given: identical logical formats but explicitly wider retained physical slots.
        shape = GraphShape(3, 4, 5, 2, 2, 3, False)
        original = _formats()
        wide = replace(original, storage=replace(original.storage, compute_parameter=8, master=8))
        # When: both complete-step inventories are derived.
        narrow_stages, wide_stages = graph_work(shape, original), graph_work(shape, wide)
        # Then: actual byte estimates increase without changing the mathematical operation count.
        assert sum(stage.semantic_bytes for stage in wide_stages) > sum(
            stage.semantic_bytes for stage in narrow_stages
        )
        assert sum(stage.matrix_operations for stage in wide_stages) == sum(
            stage.matrix_operations for stage in narrow_stages
        )

    def test_should_keep_small_and_vector_moments_fp32_when_hybrid_storage_is_selected(
        self,
    ) -> None:
        # Given: tiny matrices and one-dimensional scales are not Q8 eligible.
        shape = GraphShape(3, 4, 5, 2, 2, 3, True)
        formats = replace(_formats(), optimizer="hybrid_blockwise_adamw8bit")
        # When: the between-step storage boundaries are inventoried.
        stages = {stage.name: stage for stage in optimizer_work(shape, formats)}
        # Then: no Q8 decode/encode work is invented for ineligible parameter tensors.
        assert "q8_decode" not in stages
        assert "q8_encode" not in stages
        assert stages["hybrid_blockwise_adamw8bit"].written_bytes == 3 * 154 * 4

    def test_should_keep_component_distances_when_whole_step_mechanisms_are_missing(self) -> None:
        # Given: a matched observed copy/GEMM rung and a full-step timing observation.
        shape, rung = GraphShape(3, 4, 5, 2, 2, 3, True), _rung()
        point = PointContext("a" * 64, "rocblas", 0.1)
        # When: the tool derives both separately scoped diagnostic views.
        report = derive_hardware_limit_diagnostic(
            shape, _formats(), point, (rung,), memory_rung=rung
        )
        # Then: covered distances survive, but exp/sqrt/optimizer work has no fabricated peak.
        assert any(
            row["status"] == "measured_component_model" for row in report["compute_components"]
        )
        assert report["memory_component"]["status"] == "measured_semantic_memory_model"
        assert report["whole_point"]["status"] == "not_measured"
        assert any("sqrt" in mechanism for mechanism in report["whole_point"]["missing_mechanisms"])
        assert report["publication_eligible"] is False


class TestWhenAProbeRungIsSelected:
    @pytest.mark.parametrize(
        ("rung", "expected"),
        [
            pytest.param(replace(_rung(), provider="other-library"), None, id="different-provider"),
            pytest.param(replace(_rung(), context_sha256="c" * 64), None, id="different-context"),
            pytest.param(
                replace(_rung(), matrix_format=MatrixFormat("bf16", "fp32", "fp32")),
                None,
                id="different-physical-format",
            ),
        ],
    )
    def test_should_refuse_crossed_rungs_when_a_required_identity_differs(
        self, rung: MeasuredRung, expected: None
    ) -> None:
        # Given: an unrelated rung with only one identity/format component changed.
        unrelated = rung
        # When: exact machine/toolchain/power/provider/format selection runs.
        selected = select_compute_rung(
            (unrelated,), ("a" * 64, "rocblas"), (4, 4, 4), _formats().forward
        )
        # Then: the unrelated result is not a substitute for a missing actual probe.
        assert selected is expected

    def test_should_mark_off_ladder_when_the_requested_footprint_is_too_far_away(self) -> None:
        # Given: one measured small rung and a much larger requested matrix.
        rung = _rung()
        # When: the log-footprint selection is applied without extrapolation.
        selected = select_compute_rung(
            (rung,), ("a" * 64, "rocblas"), (1024, 1024, 1024), _formats().forward
        )
        # Then: the caller receives the limitation rather than an invented percentage.
        assert selected is not None
        assert selected.off_ladder is True
        assert selected.square_ladder_shape_approximation is True


class TestWhenDiagnosticInputsAreInvalid:
    @pytest.mark.parametrize(
        "value",
        [
            pytest.param(True, id="boolean"),
            pytest.param(-1, id="negative"),
            pytest.param(1 << 64, id="overflow"),
        ],
    )
    def test_should_refuse_invalid_extents_when_unsigned_work_is_derived(self, value: int) -> None:
        # Given: a value outside the exact unsigned work domain.
        invalid = value
        # When: bounded extent arithmetic admits it.
        with pytest.raises(ConfigurationError) as failure:
            extent(invalid)
        # Then: Boolean aliases, negatives and overflow cannot reach byte/FLOP calculations.
        failure.match("uint64|exact integers")

    @pytest.mark.parametrize(
        "value",
        [
            pytest.param(0.0, id="zero"),
            pytest.param(math.inf, id="infinite"),
            pytest.param(math.nan, id="nan"),
            pytest.param(-0.1, id="negative"),
        ],
    )
    def test_should_refuse_invalid_durations_when_a_full_step_is_projected(
        self, value: float
    ) -> None:
        # Given: no finite positive ordinary full-step duration.
        invalid = value
        # When: the point context is constructed.
        with pytest.raises(ConfigurationError) as failure:
            PointContext("a" * 64, "rocblas", invalid)
        # Then: no nonfinite or zero distance is serialized.
        failure.match("finite and positive")


def _model_document() -> JsonObject:
    return cast(
        JsonObject,
        {
            "shape": asdict(GraphShape(3, 4, 5, 2, 2, 3, True)),
            "formats": asdict(_formats()),
            "point": asdict(PointContext("a" * 64, "rocblas", 0.1)),
            "measurement_basis": "ordinary_train_session_completed_work_v1",
        },
    )


class TestWhenTheStandalonePrivateCliRuns:
    def test_should_retain_an_inventory_when_no_actual_native_probe_has_been_acquired(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a caller-owned private point projection, not a public/qualified benchmark receipt.
        point, probes, output = (
            tmp_path / "point.json",
            tmp_path / "probes.json",
            tmp_path / "result.json",
        )
        point.write_text(json.dumps(_model_document()), encoding="utf-8")
        probes.write_text(
            json.dumps({"reports": [], "memory_report_sha256": None}), encoding="utf-8"
        )
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "hardware_limits",
                "derive",
                "--input",
                str(point),
                "--probes",
                str(probes),
                "--repository-root",
                str(tmp_path),
                "--output",
                str(output),
            ],
        )
        # When: the standalone entrypoint derives and create-once publishes its private views.
        status = main()
        report = json.loads(output.read_bytes())
        # Then: missing observations are explicit; no fixture becomes a measured hardware result.
        assert status == 0
        assert report["whole_point"]["status"] == "not_measured"
        assert report["memory_component"]["status"] == "not_measured"
        assert all(row["status"] == "not_measured" for row in report["compute_components"])
        assert report["point_projection_scope"] == "caller_owned_not_publicly_admitted_or_qualified"
        assert report["publication_eligible"] is False

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            pytest.param(
                "measurement_basis",
                "unknown_forward_basis_v0",
                id="wrong-training-basis",
            ),
            pytest.param("unregistered_field", None, id="unknown-private-input-field"),
        ],
    )
    def test_should_refuse_a_wrong_projection_when_closed_private_fields_do_not_match(
        self, field: str, value: str | None
    ) -> None:
        # Given: a point projection that cannot authenticate this training inventory's domain.
        document = _model_document()
        document[field] = value
        # When: the private input boundary admits the explicit projection.
        with pytest.raises(ConfigurationError) as failure:
            parse_model_input(document)
        # Then: no extra field or inference duration is silently treated as a training step.
        failure.match("fields differ|ordinary_train_session_completed_work_v1")
