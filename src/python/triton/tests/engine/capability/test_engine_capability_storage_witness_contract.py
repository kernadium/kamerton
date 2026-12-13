"""Completed-failure records reject reproducing or malformed readbacks, without device work."""

from dataclasses import replace
from typing import Any, cast

import pytest

from kamerton_triton.engine.capability.capability_identity import CapabilitySnapshotError
from kamerton_triton.engine.capability.capability_probe import (
    CapabilityStorageWitnessMismatchError,
    ExecutedKernelProbe,
)


class WhenAFailedStorageWitnessIsConstructed:
    @pytest.mark.parametrize(
        "detail,executed",
        (
            pytest.param("", False, id="blank-detail"),
            pytest.param(" ", False, id="whitespace-detail"),
            pytest.param(1, False, id="nonstring-detail"),
            pytest.param("failed despite execution", True, id="detail-on-executed-success"),
        ),
    )
    def should_reject_unavailable_detail_when_an_executed_observation_is_rebuilt(
        self, detail: object, executed: bool
    ) -> None:
        # Given: completed successful kernel metadata, not an unavailable proof.
        probe = (
            ExecutedKernelProbe(True, "c" * 64, "hip", "3.8.0", 32, 0, 0, None, "forbid")
            if executed
            else ExecutedKernelProbe(False, None, None, None, None, None, None, "Unavailable")
        )
        # When: the actual record checks an unavailable-proof detail on that success.
        with pytest.raises(
            CapabilitySnapshotError, match="requires a failed observation"
        ) as failure:
            replace(probe, failure_detail=cast(Any, detail))
        # Then: source/detail fields cannot mix success and failed observation records.
        assert str(failure.value) == "unavailable proof detail requires a failed observation"

    def should_refuse_false_when_the_completed_readback_actually_reproduces(self) -> None:
        # Given: a completed zero-result readback with a clear nonfinite flag.
        compiled = object()
        # When: the actual failed-witness constructor is asked to classify it as false.
        with pytest.raises(ValueError, match="reproducing storage witness") as failure:
            CapabilityStorageWitnessMismatchError(compiled, (0,), 0)
        # Then: a successful readback cannot manufacture a negative capability.
        assert str(failure.value) == "a reproducing storage witness cannot be classified false"

    @pytest.mark.parametrize(
        "changes",
        (
            pytest.param({"executed": False}, id="no-completed-execution"),
            pytest.param({"failed_output_words": [1]}, id="words-not-an-exact-tuple"),
            pytest.param({"failed_output_words": ()}, id="no-readback-words"),
            pytest.param({"failed_output_words": (True,)}, id="boolean-word"),
            pytest.param({"failed_output_words": (-1,)}, id="negative-word"),
            pytest.param({"failed_output_words": None}, id="missing-readback"),
            pytest.param({"failed_nonfinite_flag": None}, id="missing-flag"),
            pytest.param({"failed_nonfinite_flag": True}, id="boolean-flag"),
            pytest.param({"failed_nonfinite_flag": -1}, id="negative-flag"),
            pytest.param(
                {"failed_output_words": (0,), "failed_nonfinite_flag": 0},
                id="reproducing-readback",
            ),
        ),
    )
    def should_reject_invalid_failure_fields_when_an_executed_probe_is_rebuilt(
        self, changes: dict[str, Any]
    ) -> None:
        # Given: one actual typed nonreproducing probe and one independently invalid field.
        probe = ExecutedKernelProbe(
            True, "c" * 64, "hip", "3.8.0", 32, 0, 0, None, "forbid", (1,), 1
        )
        # When: the real record reauthenticates that changed readback or execution state.
        with pytest.raises(CapabilitySnapshotError, match="actual readback") as failure:
            replace(probe, **changes)
        # Then: every failed-witness guard rejects its malformed or reproducing observation.
        assert str(failure.value) == "failed storage witness must retain actual readback"
