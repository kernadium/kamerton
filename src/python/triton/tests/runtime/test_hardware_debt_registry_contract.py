"""Given/When/Then contract: Triton's hardware-debt registry and the consumers of its literals.

The committed registry must parse, hold unexpired measured_for_named_target entries, and match
its consumer test exactly (the same row ids, no word literal of the consumer's own). Each rule
is proven on a mutation of the committed bytes or of the consumer source, so the checker can
fail for the rule it names.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Final

import pytest

from tests.kernels.contraction.test_contraction_sensitive_inputs_triton import ENTRY
from tests.runtime.hardware_debt_test_support import (
    PROJECT,
    REGISTRY_PATH,
    HardwareDebtRegistryError,
    load_hardware_debt_entry,
    parse_registry,
    reconcile_consumer,
    require_unexpired,
)

type _Document = dict[str, object]
type _Mutation = Callable[[_Document], None]

_EXPIRED_INSTANT: Final = datetime(2027, 6, 8, tzinfo=UTC)


def _committed() -> _Document:
    document: _Document = json.loads(REGISTRY_PATH.read_bytes())
    return document


def _first_entry(document: _Document) -> dict[str, object]:
    entries = document["entries"]
    assert isinstance(entries, list)
    entry = entries[0]
    assert isinstance(entry, dict)
    return entry


def _first_row(document: _Document) -> dict[str, object]:
    rows = _first_entry(document)["rows"]
    assert isinstance(rows, dict)
    row = rows["rms-norm-normalized"]
    assert isinstance(row, dict)
    return row


def _drop_owner(document: _Document) -> None:
    del _first_entry(document)["owner"]


def _date_only_expiry(document: _Document) -> None:
    _first_entry(document)["expiry"] = "2027-03-23"


def _lowercase_word(document: _Document) -> None:
    _first_row(document)["strict_word"] = "0x3e921c2d"


def _other_scheme(document: _Document) -> None:
    _first_entry(document)["target_identity_scheme"] = "architecture_name"


def _duplicate_entry(document: _Document) -> None:
    entries = document["entries"]
    assert isinstance(entries, list)
    entries.append(copy.deepcopy(entries[0]))


def _short_input(document: _Document) -> None:
    inputs = _first_row(document)["inputs"]
    assert isinstance(inputs, dict)
    inputs["residual_stream"] = {"binary32_words": ["0x400C1136"], "shape": [1, 2]}


def _other_schema(document: _Document) -> None:
    document["schema"] = "kamerton.python_triton.hardware_debt_registry/v0"


class WhenTheCommittedRegistryIsRead:
    def should_bind_every_consumer_row_to_a_registered_literal(self) -> None:
        # Given: the committed entry and the source of the test that consumes it
        entry = load_hardware_debt_entry(ENTRY)
        source = (PROJECT / entry.consumer).read_text(encoding="utf-8")

        # When: the consumer is reconciled with the entry
        reconcile_consumer(entry, source)

        # Then: seven measured rows on the registered named target and owner remain bound
        assert (entry.named_target_id, entry.owner, len(entry.rows)) == (
            "gfx1151",
            "engine:python_triton",
            7,
        )

    def should_hold_an_entry_whose_expiry_has_not_passed(self) -> None:
        # Given: the committed entry
        entry = load_hardware_debt_entry(ENTRY)

        # When: its expiry is checked against the current instant
        require_unexpired(entry, datetime.now(UTC))

        # Then: the debt stays time-bounded: its expiry is a later instant than its measurement
        assert entry.expiry > datetime(2026, 12, 1, tzinfo=UTC)


class WhenARegistryMutationIsParsed:
    @pytest.mark.parametrize(
        ("mutate", "rule_id"),
        (
            pytest.param(_drop_owner, "HWDEBT_FIELDS", id="missing-owner"),
            pytest.param(_date_only_expiry, "HWDEBT_EXPIRY_FORMAT", id="date-only-expiry"),
            pytest.param(_lowercase_word, "HWDEBT_WORD", id="lowercase-word"),
            pytest.param(_other_scheme, "HWDEBT_IDENTITY", id="other-target-scheme"),
            pytest.param(_duplicate_entry, "HWDEBT_DUPLICATE", id="duplicate-entry"),
            pytest.param(_short_input, "HWDEBT_ROW", id="input-shorter-than-shape"),
            pytest.param(_other_schema, "HWDEBT_SCHEMA", id="other-schema"),
        ),
    )
    def should_reject_the_mutation_with_its_rule(self, mutate: _Mutation, rule_id: str) -> None:
        # Given: the committed registry with one rule broken
        document = _committed()
        mutate(document)

        # When: the mutated bytes are parsed
        with pytest.raises(HardwareDebtRegistryError) as rejected:
            parse_registry(json.dumps(document).encode())

        # Then: the rejection names the broken rule
        assert rejected.value.rule_id == rule_id


class WhenTheEntryOutlivesItsExpiry:
    def should_reject_the_expired_entry(self) -> None:
        # Given: the committed entry, read at its own expiry instant
        entry = load_hardware_debt_entry(ENTRY)

        # When: the expiry is checked at that instant
        with pytest.raises(HardwareDebtRegistryError) as rejected:
            require_unexpired(entry, _EXPIRED_INSTANT)

        # Then: the entry must be renewed by measuring again
        assert rejected.value.rule_id == "HWDEBT_EXPIRED"


class WhenAConsumerDivergesFromItsEntry:
    @pytest.mark.parametrize(
        ("edit", "rule_id"),
        (
            pytest.param(
                ('id="softmax-loss"', 'id="softmax-loss-unregistered"'),
                "HWDEBT_CONSUMER_ROWS",
                id="unregistered-row",
            ),
            pytest.param(
                ('ENTRY: Final = "', 'SEEDED: Final = 0x3E921C2D\nENTRY: Final = "'),
                "HWDEBT_CONSUMER_LITERAL",
                id="own-word-literal",
            ),
        ),
    )
    def should_reject_the_consumer_with_its_rule(self, edit: tuple[str, str], rule_id: str) -> None:
        # Given: the committed consumer source with one edit
        entry = load_hardware_debt_entry(ENTRY)
        source = (PROJECT / entry.consumer).read_text(encoding="utf-8")
        assert source.count(edit[0]) == 1
        edited = source.replace(*edit)

        # When: the edited consumer is reconciled
        with pytest.raises(HardwareDebtRegistryError) as rejected:
            reconcile_consumer(entry, edited)

        # Then: the rejection names the broken rule
        assert rejected.value.rule_id == rule_id
