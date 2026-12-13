"""Execute authored scalar KATs, then inspect the live dependency boundary; no pytest."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import struct
import sys
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import cast

# Authored numerical-answer corpus identity, unchanged from test_strict_math.py.
_CORPUS_SHA256 = "69ca5d87b2778f46621e1f26c6e243f9b37a4ee9feedd5d1b5a67ad6bd77cd51"
_EXPONENT_MASK = 0xFF
_FMA_MIDPOINT_BITS = 0x3FC0_0001


def _object(value: object) -> dict[str, object]:
    assert isinstance(value, dict)
    return cast(dict[str, object], value)


def _text(row: dict[str, object], field: str) -> str:
    value = row[field]
    assert isinstance(value, str)
    return value


def _rows(corpus: dict[str, object], operation: str) -> list[dict[str, object]]:
    rows = _object(corpus["operations"])[operation]
    assert isinstance(rows, list)
    return [_object(row) for row in rows]


def _float(bits: int) -> float:
    return cast(float, struct.unpack("<f", struct.pack("<I", bits))[0])


def _finite(bits: int) -> bool:
    return (bits >> 23) & _EXPONENT_MASK != _EXPONENT_MASK


def _outcome(action: Callable[[], float], supported: bool, expected: object) -> None:
    random_input_error = cast(
        type[Exception],
        importlib.import_module("kamerton_canonical.random_number_generation").RandomInputError,
    )

    try:
        observed = action()
    except random_input_error:
        assert not supported
    else:
        assert supported
        expected_row = _object(expected)
        if "bits" in expected_row:
            bits = struct.unpack("<I", struct.pack("<f", observed))[0]
            assert f"{bits:08x}" == _text(expected_row, "bits")
        else:
            assert expected_row["class"] == "positive_infinity"
            assert math.isinf(observed) and observed > 0.0


def _strict_math(corpus: dict[str, object]) -> int:
    normal = importlib.import_module(
        "kamerton_canonical.random_number_generation"
    ).CanonicalNormalMath()
    count = 0
    for operation in ("log32", "sqrt32"):
        method = normal.log32 if operation == "log32" else normal.sqrt32
        for row in _rows(corpus, operation):
            bits = int(_text(row, "input_bits"), 16)
            positive = bits >> 31 == 0
            supported = _finite(bits) and (
                positive and bits != 0
                if operation == "log32"
                else positive or bits & 0x7FFF_FFFF == 0
            )
            _outcome(partial(method, _float(bits)), supported, row["expected"])
            count += 1
    for row in _rows(corpus, "div32"):
        numerator = int(_text(row, "numerator_bits"), 16)
        denominator = int(_text(row, "denominator_bits"), 16)
        supported = _finite(numerator) and _finite(denominator) and denominator & 0x7FFF_FFFF != 0
        _outcome(
            partial(normal.div32, _float(numerator), _float(denominator)),
            supported,
            row["expected"],
        )
        count += 1
    return count


def _random_and_fused_kats() -> None:
    binary32 = importlib.import_module("kamerton_canonical.data_type.binary32")
    random = importlib.import_module("kamerton_canonical.random_number_generation")

    # Same independent published zero vector and stream-prefix KAT as test_prng_initialization.
    assert random.philox4x32_10((0, 0, 0, 0), (0, 0)) == (
        0x6627_E8D5,
        0xE169_C58D,
        0xBC57_AC4C,
        0x9B00_DBD8,
    )
    stream = random.construct_stream(stream_id=0x1000_0000_0000_0000, seed=0)
    assert random.generate_words(stream, word_offset=0, word_count=4) == (
        0x587B_E05D,
        0xCCEB_B3D7,
        0x5DD6_29EF,
        0xBECE_FE79,
    )
    for word, expected in (
        (0, 0),
        (0xFF, 0),
        (0x100, 0x3380_0000),
        (0x8000_0000, 0x3F00_0000),
        (0xFFFF_FFFF, 0x3F7F_FFFF),
    ):
        assert random.binary32_bits(random.uniform_fraction(word)) == expected
    # Same authored tiny-midpoint counterexample as test_tolerance_arithmetic: not binary64 FMA.
    incoming = binary32.fused_multiply_add_binary32_bits(0x9780_0000, 0x3F80_0000, 0)
    assert (
        binary32.fused_multiply_add_binary32_bits(0x3F80_0001, 0x3FC0_0000, incoming)
        == _FMA_MIDPOINT_BITS
    )


def _sampler_kats(corpus: dict[str, object]) -> int:
    random = importlib.import_module("kamerton_canonical.random_number_generation")
    cases = _object(corpus["philox_sampler"])["cases"]
    assert isinstance(cases, list) and cases
    normal = random.CanonicalNormalMath()
    for value in cases:
        row = _object(value)
        ordinal = row["matrix_ordinal"]
        assert type(ordinal) is int
        actual = random.normal_conversion(
            key=int(_text(row, "seed"), 16),
            random_matrix_ordinal=ordinal,
            element_index=int(_text(row, "element_index"), 16),
            normal_math=normal,
        )
        expected = _object(row["N"])
        assert expected["status"] == "accepted"
        bits = struct.unpack("<I", struct.pack("<f", actual))[0]
        assert f"{bits:08x}" == _text(expected, "z_bits")
    return len(cases)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_root", type=Path)
    parser.add_argument("dependency_root", type=Path)
    parser.add_argument("--violation", choices=("numpy", "project", "data-type", "mpmath-version"))
    args = parser.parse_args()
    root = args.source_root.resolve(strict=True)
    sys.path[:0] = [
        str(root / "canonical-reference/src"),
        str(args.dependency_root.resolve(strict=True)),
    ]
    binary32 = importlib.import_module("kamerton_canonical.data_type.binary32")

    if args.violation == "mpmath-version":
        binary32.mpmath.__version__ = "not-the-pinned-version"
    payload = (
        root / "canonical-reference/tests/fixtures/strict_math/strict-math-kats.json"
    ).read_bytes()
    assert hashlib.sha256(payload).hexdigest() == _CORPUS_SHA256
    document: object = json.loads(payload)
    count = _strict_math(_object(document))
    assert count > 0
    _random_and_fused_kats()
    normal_count = _sampler_kats(_object(document))
    if args.violation in {"numpy", "project", "data-type"}:
        importlib.import_module(
            {
                "numpy": "numpy",
                "project": "kamerton_canonical.configuration",
                "data-type": "kamerton_canonical.data_type.errors",
            }[args.violation]
        )
    project = {
        name
        for name in sys.modules
        if name == "kamerton_canonical" or name.startswith("kamerton_canonical.")
    }
    unexpected_project = sorted(
        name
        for name in project
        if name
        not in {
            "kamerton_canonical",
            "kamerton_canonical.data_type",
            "kamerton_canonical.data_type.binary32",
            "kamerton_canonical.random_number_generation",
        }
        and not name.startswith("kamerton_canonical.random_number_generation.")
    )
    external = (
        {name.partition(".")[0] for name in sys.modules}
        - sys.stdlib_module_names
        - {"__main__", "kamerton_canonical", "mpmath"}
    )
    assert not unexpected_project, unexpected_project
    assert not external, sorted(external)
    assert "numpy" not in sys.modules and "pytest" not in sys.modules
    assert binary32.mpmath.__version__ == "1.3.0"
    print(
        json.dumps(
            {
                "strict_math_rows": count,
                "normal_rows": normal_count,
                "random_and_fused_kats": "passed",
                "project_modules": sorted(project),
                "unexpected_external": sorted(external),
            }
        )
    )


if __name__ == "__main__":
    main()
