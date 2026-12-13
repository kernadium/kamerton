"""Inactive JAX-owned capture selection admission over one retained family JSON mechanism."""

from typing import cast

from kamerton_canonical.runner.protocol.request_records import (
    SelectionJsonFormatError,
    decode_canonical_selection_json,
)

from kamerton_jax.engine.differentiation._diagnostic_capture_arrays import (
    require_capture_signal_groups,
)

from .._ordinary_errors import OrdinaryRequestError, invalid


def admit_capture_selection(payload: bytes) -> tuple[str, ...]:
    """Admit fields and groups only after caller authentication of exact original bytes."""
    try:
        document = decode_canonical_selection_json(payload)
    except SelectionJsonFormatError as error:
        raise OrdinaryRequestError("io_or_format_error", 4, str(error)) from error
    if type(document) is not dict or set(document) != {"signal_groups"}:
        raise invalid("diagnostic capture fields differ from signal_groups")
    values = cast(dict[str, object], document)["signal_groups"]
    if type(values) is not list or any(type(value) is not str for value in values):
        raise invalid("diagnostic capture groups must be strings")
    try:
        return require_capture_signal_groups(tuple(cast(list[str], values)))
    except ValueError as error:
        raise invalid(str(error)) from error
