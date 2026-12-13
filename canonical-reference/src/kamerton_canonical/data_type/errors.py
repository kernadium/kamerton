"""Data-type-owned refusal type over the language-support project error root."""

from ..errors import CanonicalReferenceError


class DataTypeError(CanonicalReferenceError):
    """Refuse an invalid tensor dtype, shape, mode, or finite-value boundary."""
