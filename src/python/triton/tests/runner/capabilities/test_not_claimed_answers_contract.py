"""Missing-proof projection on explicitly synthetic CPU boundaries."""

import json
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import pytest

from kamerton_triton.engine.capability.capability_identity import CapabilitySnapshotError
from kamerton_triton.engine.capability.capability_query import _compose_capability_snapshot
from kamerton_triton.runner.__main__ import _execute
from kamerton_triton.runner.capabilities.ordinary_capabilities import execute_capabilities
from tests.runner.capabilities.capability_test_support import (
    PRODUCER_IDENTITY,
    capabilities_request,
    capability_observations,
    install_capability_device_boundary,
)
from tests.runner.capabilities.proven_capability_test_support import proven_capability_snapshot


class WhenAProductionAnswerLacksProof:
    def should_publish_named_gaps_without_boolean_or_instruction_inference(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: synthetic executed-probe metadata, with no full library/instruction proof.
        install_capability_device_boundary(monkeypatch)
        request = capabilities_request(tmp_path)
        # When: the actual public owner captures and publishes the answers.
        result = execute_capabilities(
            json.dumps(request).encode(),
            tmp_path,
            tmp_path / "outputs/report.json",
            request_file_name="request.json",
        )
        document = json.loads((tmp_path / "outputs/report.json").read_bytes())["capabilities"]
        # Then: BF16/FP32 only; unproven negatives have null evidence and named missing proof.
        assert result.exit_code == 0
        assert [row["dtype"] for row in document["device_rows"][0]["dtype_capabilities"]] == [
            "bf16",
            "fp32",
        ]
        missing = [
            row for row in document["predicate_rows"] if row["predicate_value"] == "not_claimed"
        ]
        assert len(missing) == 4
        assert all(row["missing_proof"] and row["evidence_reference"] is None for row in missing)
        assert document["device_rows"][0]["instruction_routes"] == []

    @pytest.mark.parametrize(
        "fault",
        (
            pytest.param("missing", id="missing-proof"),
            pytest.param("query", id="fabricated-query"),
            pytest.param("false", id="unknown-to-false"),
        ),
    )
    def should_refuse_inferred_support_when_an_unclaimed_snapshot_answer_is_mutated(
        self, fault: str
    ) -> None:
        # Given: the real snapshot constructor applied to synthetic observations.
        snapshot = _compose_capability_snapshot(capability_observations(), PRODUCER_IDENTITY)
        row = snapshot.dtype_capabilities[0]

        def _mutate_row() -> object:
            if fault == "missing":
                return replace(row, native_matrix_core_missing_proof=None)
            if fault == "query":
                return replace(row, native_matrix_core_query=row.type_present_query)
            return replace(row, native_matrix_core_on_this_device=False)

        # When: one absence/proof/negative mutation rebuilds the same typed answer.
        with pytest.raises(CapabilitySnapshotError):
            _mutate_row()
        # Then: no unclaimed answer becomes a boolean or resolving instruction claim.
        assert row.native_matrix_core_on_this_device == "not_claimed"

    @pytest.mark.parametrize(
        "location",
        (
            pytest.param("requested", id="requested-execution"),
            pytest.param("configuration", id="configuration-execution"),
        ),
    )
    def should_reject_fp16_when_the_fixed_recipe_is_checked_before_device_work(
        self, tmp_path: Path, location: str
    ) -> None:
        # Given: recognized FP16 in a recipe request, with no device boundary installed.
        document = capabilities_request(tmp_path)
        selected = (
            cast(dict[str, Any], document["requested_execution"])
            if location == "requested"
            else cast(dict[str, Any], document["configuration"]).setdefault(
                "execution_configuration", {}
            )
        )
        selected.update(compute_dtype="fp16", storage_dtype="fp16")
        # When: the actual CLI dispatch receives that recipe.
        result = _execute(
            "capabilities",
            json.dumps(document).encode(),
            tmp_path / "request.json",
            tmp_path / "outputs/report.json",
        )
        # Then: exit2 names recipe policy, not a false hardware predicate or missing proof.
        assert result.exit_code == 2 and result.status == "usage_or_configuration_error"
        assert (
            result.error is not None and result.error.reason_code == "fp16_not_in_training_recipe"
        )
        assert result.refusal is None and result.outputs == ()

    def should_reject_spliced_missing_proof_when_a_typed_snapshot_is_reauthenticated(self) -> None:
        # Given: a valid typed unclaimed answer and different but nonblank missing proof.
        snapshot = _compose_capability_snapshot(capability_observations(), PRODUCER_IDENTITY)
        row = replace(
            snapshot.dtype_capabilities[0],
            native_matrix_core_missing_proof="different retained proof was not observed",
        )
        # When: the actual snapshot owner resolves its retained missing-proof join.
        with pytest.raises(CapabilitySnapshotError, match="retained missing proof"):
            replace(snapshot, dtype_capabilities=(row, *snapshot.dtype_capabilities[1:]))
        # Then: type-valid strings cannot replace the authenticated reason.
        assert row.native_matrix_core_on_this_device == "not_claimed"

    def should_reject_vector_tiles_when_the_matrix_answer_remains_unclaimed(self) -> None:
        # Given: an honest unknown matrix answer and a structurally valid historical vector row.
        snapshot = _compose_capability_snapshot(capability_observations(), PRODUCER_IDENTITY)
        route = proven_capability_snapshot().instruction_routes[0]
        # When: the actual snapshot owner checks the optional vector row's negative prerequisite.
        with pytest.raises(CapabilitySnapshotError, match="requires a proven false matrix answer"):
            replace(snapshot, instruction_routes=(route,))
        # Then: the unknown matrix answer cannot justify a not-applicable tile claim.
        assert snapshot.dtype_capabilities[0].native_matrix_core_on_this_device == "not_claimed"
