"""Ordinary later-state graph and optimizer producers agree on actual persisted generations."""

import json
from pathlib import Path

import pytest
from kamerton_canonical.runner.protocol.report_records import serialize_report

from kamerton_triton.configuration import NumericDataType, OptimizerVariant
from kamerton_triton.runner.graph.ordinary_forward import (
    execute_ordinary_backward,
    execute_ordinary_forward,
)
from kamerton_triton.runner.training.ordinary_apply_optimizer import (
    execute_ordinary_apply_optimizer,
)
from kamerton_triton.runner.training.ordinary_train_step import execute_ordinary_train_step
from tests.runner.ordinary.continuation.ordinary_continuation_test_support import (
    apply_from_backward,
    cached_backward,
    continuation_document,
    graph_document,
)


class WhenOrdinaryLaterStateContinues:
    @pytest.mark.parametrize(
        "dtype", [NumericDataType.FP32, NumericDataType.BF16], ids=("fp32", "bf16")
    )
    def should_adopt_later_generation_through_actual_cache_restore_and_apply(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        dtype: NumericDataType,
    ) -> None:
        # Given: an actual ordinary update followed by a producer-authorized retained cache
        document, preceding = continuation_document(tmp_path, monkeypatch, dtype=dtype)
        backward = cached_backward(tmp_path, document)
        # When: cache-restored native backward supplies the isolated optimizer authority
        apply = apply_from_backward(tmp_path, document, backward)
        report = execute_ordinary_apply_optimizer(
            json.dumps(apply).encode(), tmp_path, tmp_path / "applied/report.json"
        )
        # Then: all three ordinary boundaries preserve the original later generation
        assert report.status == "success", report.error
        source = json.loads(serialize_report(preceding))["provenance"]["update_evidence"]["after"]
        evidence = json.loads(serialize_report(report))["provenance"]["update_evidence"]
        assert evidence["before"]["parameter_generation_id"] == source["parameter_generation_id"]
        assert evidence["after"]["update_count"] == "2"

    @pytest.mark.parametrize(
        "dtype", [NumericDataType.FP32, NumericDataType.BF16], ids=("fp32", "bf16")
    )
    @pytest.mark.parametrize("variant", list(OptimizerVariant), ids=("adamw32", "hybrid"))
    def should_produce_real_later_gradients_then_apply_the_same_transaction_as_train_step(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        dtype: NumericDataType,
        variant: OptimizerVariant,
    ) -> None:
        # Given: a real complete ordinary preceding update, never a fabricated producer receipt
        document, preceding = continuation_document(
            tmp_path, monkeypatch, dtype=dtype, variant=variant
        )
        graph = graph_document(document, verb="backward")
        # When: whole-step and ordinary backward -> apply execute current native owners
        backward = execute_ordinary_backward(
            json.dumps(graph).encode(), tmp_path, tmp_path / "graph/report.json"
        )
        assert backward.status == "success", backward.error
        apply = apply_from_backward(tmp_path, document, backward)
        isolated = execute_ordinary_apply_optimizer(
            json.dumps(apply).encode(), tmp_path, tmp_path / "applied/report.json"
        )
        whole = execute_ordinary_train_step(
            json.dumps(document).encode(), tmp_path, tmp_path / "continued/report.json"
        )
        # Then: both start at the actual preceding generation and publish exactly the second update
        assert isolated.status == "success", isolated.error
        assert whole.status == "success", whole.error
        source = json.loads(serialize_report(preceding))["provenance"]["update_evidence"]["after"]
        snapshot = json.loads(serialize_report(backward))["provenance"]["snapshots"][0]
        assert snapshot["parameter_generation_id"] == source["parameter_generation_id"]
        assert snapshot["parameter_generation_id"] != snapshot["parameter_fingerprint_sha256"]
        for report in (isolated, whole):
            evidence = json.loads(serialize_report(report))["provenance"]["update_evidence"]
            assert evidence["before"]["update_count"] == "1"
            assert evidence["after"]["update_count"] == "2"
            assert (
                evidence["before"]["parameter_generation_id"] == source["parameter_generation_id"]
            )
        expected = {item.name: item for item in whole.outputs}
        for reference in isolated.outputs:
            assert (tmp_path / reference.path).read_bytes() == (
                tmp_path / expected[reference.name].path
            ).read_bytes()
        isolated_provenance = json.loads(serialize_report(isolated))["provenance"]
        whole_provenance = json.loads(serialize_report(whole))["provenance"]
        for field in ("update_evidence", "source_state_configuration_sha256"):
            assert isolated_provenance[field] == whole_provenance[field]

    @pytest.mark.parametrize("authority", [False, True], ids=["graph-only", "adopted"])
    def should_keep_graph_only_and_report_adopted_captures_distinct(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        authority: bool,
    ) -> None:
        # Given: exactly the same later parameter bytes, with or without their optional authority
        document, preceding = continuation_document(tmp_path, monkeypatch)
        graph = graph_document(document, verb="forward", authority=authority, cache=True)
        # When: real forward publishes its retained native snapshot
        report = execute_ordinary_forward(
            json.dumps(graph).encode(), tmp_path, tmp_path / "graph/report.json"
        )
        # Then: graph-only uses the fingerprint; authoritative capture keeps the update generation
        assert report.status == "success", report.error
        snapshot = json.loads(serialize_report(report))["provenance"]["snapshots"][0]
        generation = json.loads(serialize_report(preceding))["provenance"]["update_evidence"][
            "after"
        ]["parameter_generation_id"]
        assert snapshot["parameter_generation_id"] == (
            generation if authority else snapshot["parameter_fingerprint_sha256"]
        )
