"""Known-byte binding for the shared report serializer at every Triton runner publication seam."""

import json
from types import ModuleType
from typing import cast

import pytest
from kamerton_canonical.runner.protocol import report_records as shared_report_records
from kamerton_canonical.runner.protocol.report_records import EngineReport, serialize_report
from kamerton_python_shared.runner import report_projection as runner_report_projection
from kamerton_python_test_support.report_fixture import (
    known_report,
    known_report_bytes,
)

from kamerton_triton.runner import unimplemented_operations
from kamerton_triton.runner.capabilities import ordinary_capabilities as capabilities
from kamerton_triton.runner.graph import ordinary_forward
from kamerton_triton.runner.reset import reset_neurons
from kamerton_triton.runner.training import ordinary_train_step

_REQUEST_SHA256 = "0" * 64
_REPORT_FIELD_COUNT = 14


def _known_report() -> EngineReport:
    return known_report(_REQUEST_SHA256)


class WhenTritonRunnerSerializesReport:
    def should_match_shared_known_bytes_when_report_is_serialized(self) -> None:
        # Given: a closed report whose execution identities deliberately await admission
        expected = known_report_bytes(_REQUEST_SHA256)

        # When: the shared report serializer encodes it
        observed = serialize_report(_known_report())

        # Then: the exact known bytes are preserved
        assert observed == expected
        assert len(cast(dict[str, object], json.loads(observed))) == _REPORT_FIELD_COUNT

    @pytest.mark.parametrize(
        "verb_module",
        (
            pytest.param(capabilities, id="capabilities"),
            pytest.param(ordinary_forward, id="ordinary_forward"),
            pytest.param(ordinary_train_step, id="ordinary_train_step"),
            pytest.param(unimplemented_operations, id="unimplemented_operations"),
        ),
    )
    def should_publish_through_the_shared_codec_when_a_runner_verb_is_inspected(
        self, verb_module: ModuleType
    ) -> None:
        # Given: one python_triton runner verb module that publishes a PROTOCOL-001 report
        namespace = vars(verb_module)

        # When: its report record and serializer bindings are resolved
        bindings = (namespace["EngineReport"], namespace["serialize_report"])

        # Then: both are the shared canonical codec's own objects
        assert bindings == (
            shared_report_records.EngineReport,
            shared_report_records.serialize_report,
        )

    def should_publish_through_the_shared_codec_when_reset_capture_is_bound(self) -> None:
        # Given: reset execution delegates its report-last publication to one family owner.
        publication = runner_report_projection

        # When: the native capture entry and its actual publication codec are resolved.
        capture = vars(reset_neurons)["execute_captured_request"]
        namespace = vars(publication)
        bindings = (namespace["EngineReport"], namespace["serialize_report"])

        # Then: the real shared execution path retains the canonical report DTO and bytes.
        assert capture is publication.execute_captured_request
        assert bindings == (
            shared_report_records.EngineReport,
            shared_report_records.serialize_report,
        )
