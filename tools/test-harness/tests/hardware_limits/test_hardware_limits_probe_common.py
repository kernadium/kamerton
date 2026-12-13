"""Direct unit controls for shared probe-report evidence and strict JSON hooks."""

from __future__ import annotations

from pathlib import Path

import pytest
from kamerton_benchmark.hardware_limits.errors import ConfigurationError
from kamerton_benchmark.hardware_limits.probe_reports.common import (
    checked_product,
    identity_text,
    positive_native_int,
    positive_uint64_field,
    require_probe_binding,
    resolve_repository_root,
    unsigned_64,
    unsigned_64_field,
)
from kamerton_benchmark.hardware_limits.schemas import JsonObject
from kamerton_smoke.envelope import (
    object_without_duplicate_keys,
    parse_finite_json_float,
    reject_non_finite_json_token,
)

_MAXIMUM_UINT64 = (1 << 64) - 1
_EXPECTED_PRODUCT = 64
_EXPECTED_THREADS = 4
_EXPECTED_FINITE_FLOAT = 1.5


def test_should_reject_missing_or_nonexistent_root_when_resolving_repository_root(
    tmp_path: Path,
) -> None:
    # Given: an omitted root and a nonexistent path under a temporary directory.
    missing_path = tmp_path / "absent-root"
    # When: resolving repository roots for standalone roof-probe verification.
    with pytest.raises(ConfigurationError, match="explicit repository root"):
        resolve_repository_root(None, "CPU-roof")
    with pytest.raises(ConfigurationError, match="roof-probe repository root"):
        resolve_repository_root(missing_path, "roof-probe")
    resolved = resolve_repository_root(tmp_path, "CPU-roof")
    # Then: missing or omitted roots fail closed while an existing directory resolves.
    assert resolved == tmp_path.resolve()


def test_should_reject_mismatched_digest_when_checking_probe_binding() -> None:
    # Given: a probe document bound to a distinct execution-identity digest.
    document: JsonObject = {"execution_binding_sha256": "a" * 64}
    # When: requiring execution-identity binding with matching and mismatched digests.
    require_probe_binding(document, "a" * 64, "CPU roof probe")
    with pytest.raises(ConfigurationError, match="roof probe does not bind"):
        require_probe_binding(document, "b" * 64, "roof probe")
    # Then: matching digests succeed while mismatched digests fail closed.
    assert document["execution_binding_sha256"] == "a" * 64


@pytest.mark.parametrize(
    "factors",
    [
        pytest.param((0, 8), id="zero-factor"),
        pytest.param((-1, 8), id="negative-factor"),
        pytest.param((2, 1 << 63), id="uint64-overflow"),
    ],
)
def test_should_reject_invalid_or_overflowing_factors_when_computing_checked_product(
    factors: tuple[int, ...],
) -> None:
    # Given: factor tuples that are nonpositive or exceed unsigned 64-bit range.
    # When: multiplying exact work counts with checked_product.
    with pytest.raises(ConfigurationError, match="CPU-roof exact work count"):
        checked_product(*factors, label="CPU-roof")
    # Then: every invalid or overflowing product is rejected without wraparound.
    assert checked_product(2, 4, 8, label="CPU-roof") == _EXPECTED_PRODUCT


def test_should_enforce_uint64_bounds_and_nul_freedom_when_reading_probe_fields() -> None:
    # Given: boundary uint64 fields, native counts, and NUL-bearing identity text.
    document: JsonObject = {
        "zero": "0",
        "max_value": str(_MAXIMUM_UINT64),
        "overflow": str(_MAXIMUM_UINT64 + 1),
        "threads": 0,
        "good_threads": _EXPECTED_THREADS,
        "bad_name": "gfx\0bad",
        "good_name": "gfx1100",
    }
    # When: validating uint64 fields, native integers, and identity text through common guards.
    with pytest.raises(ConfigurationError, match="positive unsigned 64-bit"):
        positive_uint64_field(document, "zero")
    with pytest.raises(ConfigurationError, match="unsigned 64-bit"):
        unsigned_64_field(document, "overflow", label_prefix="CPU fitness")
    with pytest.raises(ConfigurationError, match="must be positive"):
        positive_native_int(document, "threads")
    with pytest.raises(ConfigurationError, match="contains NUL"):
        identity_text(document, "bad_name", "roof-probe")
    # Then: valid boundary fields pass with exact integer and string values.
    assert unsigned_64("0", "count") == 0
    assert positive_uint64_field(document, "max_value") == _MAXIMUM_UINT64
    assert positive_native_int(document, "good_threads") == _EXPECTED_THREADS
    assert identity_text(document, "good_name", "roof-probe") == "gfx1100"


def test_should_reject_duplicate_keys_and_non_finite_tokens_when_using_shared_json_hooks() -> None:
    # Given: duplicate JSON pairs, a NaN token, and an overflowing float literal.
    duplicate_pairs = [("alpha", 1), ("alpha", 2)]
    # When: invoking the shared strict JSON hooks exported by kamerton_smoke.envelope.
    with pytest.raises(ValueError, match="duplicate JSON field"):
        object_without_duplicate_keys(duplicate_pairs)
    with pytest.raises(ValueError, match="non-finite JSON token"):
        reject_non_finite_json_token("NaN")
    with pytest.raises(ValueError, match="non-finite JSON number"):
        parse_finite_json_float("1e400")
    # Then: valid unique pairs and finite floats return exact Python values.
    assert object_without_duplicate_keys([("alpha", 1), ("beta", 2)]) == {"alpha": 1, "beta": 2}
    assert parse_finite_json_float("1.5") == _EXPECTED_FINITE_FLOAT
