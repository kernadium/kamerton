"""Round-trip and single-fault controls for the backend-free fixture-inventory reader."""

import hashlib
import json
import re
from typing import Any, cast

import pytest
import rfc8785
from pytest import MonkeyPatch

from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.runner.protocol.protocol_records import decode_selftest_fixture_manifest
from kamerton_canonical.runner.protocol.report_records import freeze_protocol_json_object
from tests.selftest.selftest_generation_test_support import generate_selftest_for_test

type DocumentPath = tuple[str | int, ...]


def _payload(monkeypatch: MonkeyPatch) -> bytes:
    generated = generate_selftest_for_test(monkeypatch)
    return generated.bundle.snapshot()[generated.manifest_reference.path]


def _decode(payload: bytes) -> object:
    return decode_selftest_fixture_manifest(
        payload,
        expected_byte_count=len(payload),
        expected_sha256=hashlib.sha256(payload).hexdigest(),
    )


_FIELD_FAULTS: tuple[tuple[DocumentPath, object, str], ...] = (
    (
        ("generation_identity", "input_files"),
        "bad",
        "generator input files must be an array of strings",
    ),
    (
        ("generation_identity", "input_files"),
        [1],
        "generator input files must be an array of strings",
    ),
    (
        ("generation_identity", "decision_bindings"),
        "bad",
        "generation identity fields are incomplete or unknown",
    ),
    (
        ("contract_id",),
        "unsupported",
        "selftest fixture manifest identity or output encoding is unsupported",
    ),
    (
        ("artifact_set_kind",),
        "suite",
        "selftest fixture manifest identity or output encoding is unsupported",
    ),
    (
        ("common_output_encoding",),
        {},
        "selftest fixture manifest identity or output encoding is unsupported",
    ),
    (("common_rows",), {}, "selftest common rows must be a nonempty array"),
    (("common_rows",), [], "selftest common rows must be a nonempty array"),
    (("common_rows", 0, "fixture_id"), 1, "selftest common row identity is unsupported"),
    (("common_rows", 0, "fixture_id"), "unknown", "selftest common row identity is unsupported"),
    (("common_rows", 0, "purpose"), "another", "selftest common row identity is unsupported"),
    (("common_rows", 0, "contract_id"), "another", "selftest common row identity is unsupported"),
    (
        ("common_rows", 0, "comparison", "kind"),
        "numerical",
        "selftest common comparison must be exact_bytes",
    ),
    (("common_rows", 0, "input_sha256"), "bad", "selftest input must be lowercase SHA-256"),
    (
        ("common_rows", 0, "comparison", "expected_sha256"),
        "bad",
        "selftest expected output must be lowercase SHA-256",
    ),
    (
        ("common_rows", 0, "input_sha256"),
        "0" * 64,
        "selftest common row omits its retained input or answer",
    ),
    (("artifacts",), [], "selftest artifacts must be a nonempty array"),
    (
        ("artifacts", 0, "path"),
        "other/path",
        "selftest artifacts must be unique ordered content-addressed objects",
    ),
    (("route_sources",), {}, "selftest route sources must be a nonempty array"),
    (
        ("route_sources", 0, "manifest", "contract_id"),
        "kamerton:engine_protocol:1.0",
        "selftest route source must name a retained case manifest",
    ),
    (
        ("route_sources", 0, "manifest", "sha256"),
        "0" * 64,
        "selftest route source must name a retained case manifest",
    ),
    (
        ("route_sources", 0, "numeric_mode"),
        "fp16",
        "selftest route sources must retain both modes of 1a, 2a, 2b and 3",
    ),
    (("retained_suite", "root"), "elsewhere", "selftest retained suite locator is invalid"),
    (
        ("retained_suite", "manifest", "path"),
        "elsewhere",
        "selftest retained suite locator is invalid",
    ),
    (
        ("retained_suite", "manifest", "byte_count"),
        True,
        "selftest retained suite locator is invalid",
    ),
    (("retained_suite", "manifest", "byte_count"), 0, "selftest retained suite locator is invalid"),
)


class WhenTheSelftestManifestIsDecoded:
    def should_round_trip_the_generated_closed_inventory_as_an_immutable_value(
        self,
        monkeypatch: MonkeyPatch,
    ) -> None:
        # Given: actual shared fixture bytes copied from independent retained answers
        payload = _payload(monkeypatch)

        # When: the public backend-free reader authenticates and decodes the inventory
        observed = _decode(payload)

        # Then: every generated field survives in the existing immutable protocol representation
        assert observed == freeze_protocol_json_object(json.loads(payload))

    @pytest.mark.parametrize(
        ("path", "replacement", "message"),
        _FIELD_FAULTS,
        ids=(
            "input-hashes-nonarray",
            "input-hashes-nonstring",
            "bindings-nonarray",
            "manifest-contract",
            "artifact-kind",
            "output-encoding",
            "rows-nonarray",
            "rows-empty",
            "fixture-id-type",
            "fixture-id-unknown",
            "row-purpose",
            "row-contract",
            "comparison-kind",
            "input-digest-syntax",
            "answer-digest-syntax",
            "input-digest-unretained",
            "artifacts-empty",
            "artifact-path",
            "sources-nonarray",
            "source-contract",
            "source-digest",
            "source-mode",
            "suite-root",
            "suite-path",
            "suite-count-boolean",
            "suite-count-zero",
        ),
    )
    def should_refuse_one_invalid_manifest_field(
        self,
        monkeypatch: MonkeyPatch,
        path: DocumentPath,
        replacement: object,
        message: str,
    ) -> None:
        # Given: a valid generated inventory with exactly one field changed
        document = json.loads(_payload(monkeypatch))
        owner = document
        for key in path[:-1]:
            owner = owner[key]
        owner[path[-1]] = replacement
        payload = rfc8785.dumps(document)

        # When: the changed bytes retain their own correct external content identity
        # Then: the owned schema/identity refusal proves digest checking was not the only control
        with pytest.raises(CanonicalReferenceError, match=f"^{re.escape(message)}$"):
            _decode(payload)

    @pytest.mark.parametrize(
        "fault",
        [
            "unknown",
            "missing",
            "row-order",
            "duplicate-row",
            "artifact-order",
            "artifact-duplicate",
        ],
        ids=(
            "unknown",
            "missing",
            "row-order",
            "duplicate-row",
            "artifact-order",
            "artifact-duplicate",
        ),
    )
    def should_refuse_closed_field_or_inventory_order_drift(
        self,
        monkeypatch: MonkeyPatch,
        fault: str,
    ) -> None:
        # Given: a valid fixture declaration with one closed-field or ordered-inventory defect
        document = json.loads(_payload(monkeypatch))
        if fault == "unknown":
            document["unknown"] = None
        elif fault == "missing":
            del document["artifacts"]
        elif fault == "row-order":
            document["common_rows"].reverse()
        elif fault == "duplicate-row":
            document["common_rows"].append(document["common_rows"][0])
        elif fault == "artifact-order":
            document["artifacts"].reverse()
        else:
            document["artifacts"].append(document["artifacts"][-1])
        message = (
            "selftest fixture manifest fields are incomplete or unknown"
            if fault in {"unknown", "missing"}
            else "selftest common rows must be the ordered four-row inventory"
            if fault in {"row-order", "duplicate-row"}
            else "selftest artifacts must be unique ordered content-addressed objects"
        )

        # When: the reader validates a correctly authenticated but structurally invalid document
        # Then: no unknown member, omitted inventory, duplicate or reordering is accepted
        with pytest.raises(CanonicalReferenceError, match=f"^{message}$"):
            _decode(rfc8785.dumps(document))

    @pytest.mark.parametrize(
        "fault",
        ["space", "duplicate", "invalid-json", "invalid-utf8", "depth"],
        ids=("space", "duplicate", "invalid-json", "invalid-utf8", "depth"),
    )
    def should_refuse_noncanonical_or_malformed_json_bytes(
        self,
        monkeypatch: MonkeyPatch,
        fault: str,
    ) -> None:
        # Given: one defect in the encoding of an otherwise valid retained fixture manifest
        payload = _payload(monkeypatch)
        if fault == "space":
            payload += b" "
        elif fault == "duplicate":
            payload = b'{"contract_id":"ignored",' + payload[1:]
        elif fault == "invalid-json":
            payload = b"{"
        elif fault == "invalid-utf8":
            payload = b"\xff"
        else:
            payload = b"[" * 10000
        message = (
            "selftest fixture manifest must be exact canonical JSON"
            if fault in {"space", "duplicate"}
            else "selftest fixture manifest JSON or field values are invalid"
        )

        # When: the reader sees a matching external digest for those malformed bytes
        # Then: authentication cannot bless a noncanonical or unparseable representation
        with pytest.raises(CanonicalReferenceError, match=f"^{message}$"):
            _decode(payload)

    @pytest.mark.parametrize(
        "fault",
        ["type", "count-type", "count", "digest-syntax", "digest"],
        ids=("type", "count-type", "count", "digest-syntax", "digest"),
    )
    def should_require_an_exact_external_content_identity(
        self,
        monkeypatch: MonkeyPatch,
        fault: str,
    ) -> None:
        # Given: one invalid payload/count/digest value at the shared representation boundary
        payload: Any = _payload(monkeypatch)
        count: Any = len(payload)
        digest = hashlib.sha256(payload).hexdigest()
        if fault == "type":
            payload = bytearray(payload)
        elif fault == "count-type":
            count = True
        elif fault == "count":
            count += 1
        elif fault == "digest-syntax":
            digest = digest.upper()
        else:
            digest = "0" * 64
        message = (
            "selftest manifest byte count mismatch"
            if fault == "count"
            else "selftest manifest SHA-256 mismatch"
            if fault == "digest"
            else (
                "selftest manifest reader needs bytes, a nonnegative byte count, "
                "and lowercase SHA-256"
            )
        )

        # When: the reader authenticates the supplied identity before parsing any declaration
        # Then: no type coercion or mismatched external identity enters the declaration reader
        with pytest.raises(CanonicalReferenceError, match=f"^{re.escape(message)}$"):
            decode_selftest_fixture_manifest(
                cast(bytes, payload),
                expected_byte_count=count,
                expected_sha256=digest,
            )
