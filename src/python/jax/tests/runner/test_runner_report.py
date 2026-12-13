"""Known-byte binding for the shared report serializer through the python_jax runner."""

import json
import struct
from dataclasses import replace
from typing import cast

import pytest
from kamerton_canonical.runner.protocol import report_records as shared_report_records
from kamerton_python_test_support.report_fixture import (
    known_report,
    known_report_bytes,
)

from kamerton_jax.runner import EngineReport, serialize_report
from kamerton_jax.runner import __all__ as runner_exports

_REQUEST_SHA256 = "0" * 64
_REPORT_FIELD_COUNT = 14


def _known_report() -> EngineReport:
    return known_report(_REQUEST_SHA256)


class WhenJaxRunnerSerializesReport:
    @pytest.mark.parametrize(
        ("word", "expected"),
        (
            pytest.param(0x3E5FFFFFFFFFFFFF, b"2.980232238769531e-8", id="pow2-minus-one"),
            pytest.param(0x3E60000000000000, b"2.9802322387695312e-8", id="pow2-exact"),
            pytest.param(0x3E60000000000001, b"2.980232238769532e-8", id="pow2-plus-one"),
            pytest.param(0x040FFFFFFFFFFFFF, b"4.104536801298376e-289", id="tiny-minus-one"),
            pytest.param(0x0410000000000000, b"4.1045368012983762e-289", id="tiny-exact"),
            pytest.param(0x0410000000000001, b"4.104536801298377e-289", id="tiny-plus-one"),
        ),
    )
    def should_preserve_ecmascript_shortest_bytes_when_binary64_neighbors_are_serialized(
        self, word: int, expected: bytes
    ) -> None:
        # Given: exact binary64 input bits and retained Node/RFC8785 expected decimal spelling
        value = struct.unpack("<d", struct.pack("<Q", word))[0]
        report = replace(
            _known_report(),
            provenance=shared_report_records.freeze_protocol_json_object({"number": value}),
        )

        # When: the actual family representation writer emits the complete report
        observed = serialize_report(report)

        # Then: the numeric field uses exact expected bytes, not a nearest roundtrip alternative
        assert b'"provenance":{"number":' + expected + b"}" in observed
        assert struct.pack("<d", json.loads(observed)["provenance"]["number"]) == struct.pack(
            "<Q", word
        )

    def should_match_shared_known_bytes_when_report_is_serialized(self) -> None:
        # Given: a closed report whose execution identities deliberately await admission
        expected = known_report_bytes(_REQUEST_SHA256)

        # When: python_jax invokes its public report serialization seam
        observed = serialize_report(_known_report())

        # Then: the seam is the shared codec and preserves the exact known bytes
        assert EngineReport is shared_report_records.EngineReport
        assert serialize_report is shared_report_records.serialize_report
        assert all(
            name in runner_exports
            for name in ("EngineReport", "ReportContractError", "ReportSerializationError")
        )
        assert "serialize_report" in runner_exports
        assert observed == expected
        assert len(cast(dict[str, object], json.loads(observed))) == _REPORT_FIELD_COUNT
