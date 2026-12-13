"""PROTOCOL-001 ``reset_selection`` leaf: exact RFC 8785 request-local reset coordinates.

Byte count and SHA-256 are authenticated by the caller before this strict decode. JSON grammar
failures (invalid UTF-8/JSON, a BOM, duplicate keys, non-finite tokens) and noncanonical bytes
are I/O/format failures (exit 4); a well-formed leaf whose closed fields, canonical decimal
coordinates, order, uniqueness or model bounds differ is a usage failure (exit 2), matching the
registered rust_educational reset-selection admission.
"""

from kamerton_canonical.runner.protocol.protocol_records import (
    ResetSelectionFormatError,
    ResetSelectionShapeError,
)
from kamerton_canonical.runner.protocol.protocol_records import (
    decode_reset_selection as decode_reset_representation,
)
from kamerton_python_shared.runner.request_transport import decode_bounded_reset_coordinates

from kamerton_triton.configuration import ModelConfiguration

from .._ordinary_errors import ForwardRequestError, invalid


def decode_reset_selection(
    model: ModelConfiguration, payload: bytes
) -> tuple[tuple[int, int], ...]:
    """Decode the closed leaf into ascending unique (block_number, intermediate_index) pairs."""

    try:
        values = decode_reset_representation(payload)
    except ResetSelectionFormatError as error:
        raise ForwardRequestError("io_or_format_error", 4, str(error)) from error
    except ResetSelectionShapeError as error:
        raise invalid(str(error)) from error
    return decode_bounded_reset_coordinates(
        values,
        block_count=model.block_count,
        intermediate_width=model.intermediate_width,
        usage_error=invalid,
    )


__all__ = ["decode_reset_selection"]
