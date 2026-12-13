"""Host-only family data/zero semantics; no compiled device codec claim."""

import ast
import hashlib
import struct
from fractions import Fraction
from pathlib import Path
from typing import cast

import pytest
from kamerton_python_shared.optimizer.state.q8_codebook import (
    SIGNED_CODEBOOK_SHA256,
    SIGNED_CODEBOOK_WORDS,
    UNSIGNED_CODEBOOK_SHA256,
    UNSIGNED_CODEBOOK_WORDS,
    _positive_unsigned_codebook,
)
from kamerton_python_test_support.optimizer_codec import table_entry_zero_tests


def _float(word: int) -> float:
    return cast(float, struct.unpack("<f", struct.pack("<I", word))[0])


class WhenTheUnsignedFamilyTableHasAPositiveMinimum:
    @pytest.mark.parametrize(
        ("source", "expected"),
        [
            pytest.param("if scale == codebook[0]: pass", 1, id="table-entry-zero-reference"),
            pytest.param("if scale == 0.0: pass", 0, id="literal-scale-zero"),
        ],
    )
    def should_refuse_table_entry_zero_references_in_the_source_control(
        self, source: str, expected: int
    ) -> None:
        # Given: a narrow planted old-table-as-zero implementation or the actual scale-only rule.
        # When: the same source control used below inspects the comparison.
        actual = table_entry_zero_tests(source)
        # Then: table entries cannot serve as arithmetic zero references.
        assert len(actual) == expected

    def should_use_scale_zero_not_a_table_entry_in_existing_python_device_programs(self) -> None:
        # Given: actual update/reset source from Python engines owning optimizer device programs.
        root = Path(__file__).resolve().parents[5]
        # When: the narrow regression control reads every optimizer device-program module.
        findings: dict[str, list[int]] = {}
        for engine in ("triton", "jax"):
            directory = root / f"src/python/{engine}/src/kamerton_{engine}/optimizer/device_program"
            paths = tuple(sorted(directory.glob("*.py")))
            assert paths, f"missing optimizer device_program modules for {engine}"
            for path in paths:
                findings[str(path)] = table_entry_zero_tests(path.read_text())
        # Then: no Python scale predicate depends on a codebook entry.
        assert {path: rows for path, rows in findings.items() if rows} == {}

    def should_bind_one_changed_word_and_preserve_signed_payload(self) -> None:
        # Given: the actual family data consumed by all three native backends.
        words = UNSIGNED_CODEBOOK_WORDS
        # When: the selected payload and the original construction payload are authenticated.
        original = (0, *words[1:])
        # Then: exactly code0 changed; no signed payload or other unsigned entry was regenerated.
        assert words[0] == 0x336C3924 and all(_float(word) > 0 for word in words)
        assert hashlib.sha256(struct.pack("<256I", *words)).hexdigest() == UNSIGNED_CODEBOOK_SHA256
        assert (
            UNSIGNED_CODEBOOK_SHA256
            == "284627ec834de2ed9ae7938ba0c678234eb451b01f5cb053274000998db5b821"
        )
        assert (
            hashlib.sha256(struct.pack("<256I", *original)).hexdigest()
            == "305f002cc11278fb769d13b25b9fd0c7c83c8402c40a878fe086f4039fde6398"
        )
        assert (
            hashlib.sha256(struct.pack("<256I", *SIGNED_CODEBOOK_WORDS)).hexdigest()
            == SIGNED_CODEBOOK_SHA256
        )

    @pytest.mark.parametrize(
        "bad",
        [
            pytest.param(0, id="old-zero-entry"),
            pytest.param(0x80000000, id="negative-zero"),
            pytest.param(0x7F800000, id="infinity"),
        ],
    )
    def should_refuse_nonpositive_table_entries_before_a_backend_import(self, bad: int) -> None:
        # Given: one malformed entry in otherwise genuine selected data.
        words = (bad, *UNSIGNED_CODEBOOK_WORDS[1:])
        # When: the actual family data admission reads it.
        # Then: a zero/invalid table cannot become a backend constant.
        with pytest.raises(ValueError, match="OPT001_UNSIGNED_TABLE_ZERO_ENTRY"):
            _positive_unsigned_codebook(words)

    @pytest.mark.parametrize(
        ("scale", "code", "expected"),
        [
            pytest.param(0x3F800000, 0, 0x336C3924, id="scale-one"),
            pytest.param(0, 0, 0, id="zero-block"),
            pytest.param(0x00800000, 0, 0, id="normal-scale-underflow"),
            pytest.param(0x00800000, 1, 3, id="normal-scale-code-one"),
        ],
    )
    def should_allow_decode_underflow_when_positive_entries_are_scaled(
        self, scale: int, code: int, expected: int
    ) -> None:
        # Given: exact table/scale words and one prescribed R32 multiplication.
        # When: a host calculation rounds that exact float32 product once.
        decoded = struct.unpack(
            "<I", struct.pack("<f", _float(scale) * _float(UNSIGNED_CODEBOOK_WORDS[code]))
        )[0]
        # Then: positive entries are not a promise of positive decoded moments.
        assert decoded == expected

    def should_choose_the_lower_neighbor_at_the_new_first_boundary(self) -> None:
        # Given: the approved adjacent input words and the exact selected first two entries.
        left, right = map(_float, UNSIGNED_CODEBOOK_WORDS[:2])
        midpoint = (Fraction.from_float(left) + Fraction.from_float(right)) / 2
        # When: the neighboring representable fp32 inputs straddle that midpoint.
        below, above = _float(0x344C02CE), _float(0x344C02CF)
        # Then: lower-code ties stay lower; this does not introduce an encoder floor.
        assert Fraction.from_float(below) <= midpoint < Fraction.from_float(above)

    def should_share_the_family_owner_when_each_backend_import_is_inspected(self) -> None:
        # Given: Python backends that define their own optimizer device-program codebook facades.
        root = Path(__file__).resolve().parents[5]
        # When: their actual imports are read, without importing a device SDK.
        for engine in ("triton", "jax"):
            path = (
                root
                / f"src/python/{engine}/src/kamerton_{engine}/optimizer"
                / "device_program/codebook_data.py"
            )
            tree = ast.parse(path.read_text())
            # Then: each aliases the one owner, never an embedded old table.
            assert any(
                isinstance(node, ast.ImportFrom)
                and node.module == "kamerton_python_shared.optimizer.state.q8_codebook"
                for node in tree.body
            )
