"""Focused authentication and canonical-syntax tests for configuration parsing."""

from __future__ import annotations

import hashlib
import json
import struct
import unittest
from typing import cast

import rfc8785

from configuration.configuration_fixture_support import _GRAPH_CASE, _ROOT, _retained
from kamerton_iree.configuration import (
    ConfigurationError,
    parse_configuration,
    serialize_configuration,
    validate_configuration,
)

_ARCH_PATH = _ROOT / "spec" / "decisions" / "ARCH-001.json"
_FORMATTER_ROW_COUNT = 25
_CONTRACT_ID = "kamerton:configuration:1.0"


def _parse(payload: bytes) -> object:
    return parse_configuration(
        payload,
        expected_byte_count=len(payload),
        expected_sha256=hashlib.sha256(payload).hexdigest(),
    )


def _formatter_rows() -> list[dict[str, str]]:
    raw = _ARCH_PATH.read_bytes()
    document = json.loads(raw)
    rows = document["normative_value"]["allowed_external_codecs"][0]["protected_kat_asset"][
        "formatter_exact_rows"
    ]
    if not isinstance(rows, list) or len(rows) != _FORMATTER_ROW_COUNT:
        raise AssertionError("ARCH-001 formatter row denominator mismatch")
    return cast(list[dict[str, str]], rows)


class TestCanonicalConfigurationParser(unittest.TestCase):
    def test_should_retain_immutable_snapshot_when_caller_buffer_is_mutated(self) -> None:
        # Given: the exact retained canonical configuration in a mutable caller buffer.
        original = _retained(_GRAPH_CASE)
        original_sha256 = hashlib.sha256(original).hexdigest()
        caller = bytearray(original)

        # When: the bytes are authenticated and the caller subsequently mutates its storage.
        with self.assertRaises(ConfigurationError):
            parse_configuration(
                caller,  # type: ignore[arg-type]  # negative control: mutable caller buffer
                expected_byte_count=len(original),
                expected_sha256=original_sha256,
            )
        parsed = _parse(bytes(caller))
        caller[:] = b"\x00" * len(caller)

        # Then: only the opaque result owns the unchanged authenticated snapshot.
        self.assertEqual(serialize_configuration(validate_configuration(parsed)), original)
        with self.assertRaises(ConfigurationError):
            validate_configuration(object.__new__(type(parsed)))

    def test_should_match_protected_formatter_rows_when_approved_codec_runs(self) -> None:
        # Given: all 25 protected formatter rows from the exact current ARCH asset.
        rows = _formatter_rows()
        # When: the shared codec\'s approved RFC8785 implementation formats each binary64 word.
        # Then: no engine-owned formatter or answer changes the exact protected bytes.
        for row in rows:
            value = struct.unpack(">d", bytes.fromhex(row["binary64_bits_lower_hex"]))[0]
            self.assertEqual(rfc8785.dumps(value).decode("utf-8"), row["expected_json_number"])

    def test_should_refuse_noncanonical_documents_when_utf16_order_is_required(self) -> None:
        # Given: UTF-16 ordering where U+10000 sorts before U+E000 despite scalar order.
        canonical = f'{{"contract_id":"{_CONTRACT_ID}","\U00010000":0,"\ue000":0}}'.encode()
        _parse(canonical)

        # When: parsing sees encoding, canonical syntax, number, root, and contract drift.
        # Then: each malformed current candidate fails closed.
        refusals = (
            canonical + b"\n",
            f'{{"contract_id":"{_CONTRACT_ID}","\ue000":0,"\U00010000":0}}'.encode(),
            f'{{"contract_id":"{_CONTRACT_ID}","contract_id":"x"}}'.encode(),
            f'{{"contract_id":"{_CONTRACT_ID}","value":"\\/"}}'.encode(),
            f'{{"contract_id":"{_CONTRACT_ID}","value":"\\u002f"}}'.encode(),
            f'{{"contract_id":"{_CONTRACT_ID}","value":1.0}}'.encode(),
            f'{{"contract_id":"{_CONTRACT_ID}","value":9007199254740992}}'.encode(),
            b'{"contract_id":true}',
            b'{"contract_id":"other"}',
            b"{}",
            b"[]",
            b"\xef\xbb\xbf{}",
            b"{\xff}",
            (b"[" * 65) + (b"]" * 65),
        )
        for payload in refusals:
            with self.subTest(payload=payload[:80]), self.assertRaises(ConfigurationError):
                _parse(payload)

    def test_should_refuse_false_outer_identity_when_json_is_malformed(self) -> None:
        # Given: malformed JSON and adjacent false containing-boundary claims.
        payload = b"not JSON"
        digest = hashlib.sha256(payload).hexdigest()
        cases = (
            (payload, len(payload) + 1, digest, "byte count"),
            (payload, len(payload), "0" * 64, "SHA-256 mismatch"),
            (payload, len(payload), digest.upper(), "lowercase SHA-256"),
            (payload, True, digest, "nonnegative exact integer"),
            (memoryview(payload), len(payload), digest, "exact bytes"),
        )

        # When: parsing sees each false outer identity.
        # Then: each outer refusal occurs without interpreting the malformed body.
        for candidate, byte_count, sha256, expected_message in cases:
            with (
                self.subTest(expected_message=expected_message),
                self.assertRaisesRegex(
                    ConfigurationError,
                    expected_message,
                ),
            ):
                parse_configuration(
                    candidate,  # type: ignore[arg-type]  # negative control: foreign containing buffer
                    expected_byte_count=byte_count,
                    expected_sha256=sha256,
                )


if __name__ == "__main__":
    unittest.main()
