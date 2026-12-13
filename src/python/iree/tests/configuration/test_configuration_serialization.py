"""Focused exact-byte and refusal tests for configuration serialization."""

from __future__ import annotations

import unittest

from configuration.configuration_fixture_support import (
    _GRAPH_CASE,
    _TRAINING_CASE,
    _record,
    _retained,
)
from kamerton_iree.configuration import (
    ConfigurationError,
    ConfigurationRecord,
    serialize_configuration,
)


class TestConfigurationSerialization(unittest.TestCase):
    def test_should_recreate_retained_bytes_when_current_branches_are_serialized(self) -> None:
        # Given: both current immutable configuration branches and exact retained bytes.
        for case_identity in (_GRAPH_CASE, _TRAINING_CASE):
            with self.subTest(case_identity=case_identity):
                expected = _retained(case_identity)
                record = _record(case_identity)
                # When: each current record is serialized twice through the shared codec.
                first = serialize_configuration(record)
                second = serialize_configuration(record)

                # Then: each result is fresh exact canonical UTF-8 storage.
                self.assertIs(type(first), bytes)
                self.assertEqual(first, expected)
                self.assertEqual(second, expected)
                self.assertIsNot(first, second)
                self.assertFalse(first.startswith(b"\xef\xbb\xbf"))
                self.assertFalse(first.endswith(b"\n"))

    def test_should_refuse_invalid_serialization_authority_when_serialization_is_requested(
        self,
    ) -> None:
        # Given: a foreign value and an exact record forged without initialized slots.
        forged = object.__new__(ConfigurationRecord)

        # When: serialization sees the foreign and incomplete exact-type values.
        # Then: both refuse at the typed public boundary.
        with self.assertRaisesRegex(ConfigurationError, "exact type"):
            serialize_configuration(object())  # type: ignore[arg-type]  # negative control: foreign configuration owner
        with self.assertRaisesRegex(ConfigurationError, "incomplete forged"):
            serialize_configuration(forged)

    def test_should_revalidate_nested_values_when_serialization_is_requested(self) -> None:
        # Given: frozen exact records whose immutability is bypassed at each record layer.
        cases = (
            (_GRAPH_CASE, "record", "contract_id", "kamerton:configuration:1.1"),
            (_GRAPH_CASE, "model", "block_count", 100_000_001),
            (_TRAINING_CASE, "optimizer", "learning_rate", float("nan")),
            (_GRAPH_CASE, "execution", "engine_id", "Iree"),
        )

        # When: fresh serialization reauthenticates each corrupted nested value.
        # Then: no corrupted current record can produce canonical bytes.
        for case_identity, owner, field, replacement in cases:
            with self.subTest(owner=owner, field=field):
                record = _record(case_identity)
                target = {
                    "record": record,
                    "model": record.model_configuration,
                    "optimizer": record.optimizer_configuration,
                    "execution": record.execution_configuration,
                }[owner]
                self.assertIsNotNone(target)
                assert target is not None
                object.__setattr__(target, field, replacement)
                with self.assertRaises(ConfigurationError):
                    serialize_configuration(record)


if __name__ == "__main__":
    unittest.main()
