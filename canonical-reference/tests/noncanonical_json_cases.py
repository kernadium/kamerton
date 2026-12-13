"""Malformed JSON byte cases shared by strict record decoders."""

import pytest


def noncanonical_json_cases(canonical_payload: bytes) -> pytest.MarkDecorator:
    """Use the record's own valid bytes for the otherwise-valid trailing newline case."""
    return pytest.mark.parametrize(
        "payload",
        (
            pytest.param(b'{"contract_id":"x","contract_id":"y"}', id="duplicate"),
            pytest.param(b'{"contract_id":NaN}', id="nonfinite"),
            pytest.param(b"\xef\xbb\xbf{}", id="bom"),
            pytest.param(b"\xff", id="utf8"),
            pytest.param(canonical_payload + b"\n", id="newline"),
        ),
    )
