"""Language-support error root shared without numerical logic or mutable state."""


class CanonicalReferenceError(ValueError):
    """Base class for typed canonical-reference refusals."""


class ArtifactTransactionError(ValueError):
    """Refuse backend-free artifact bytes or destinations, without engine error policy."""


__all__ = ["ArtifactTransactionError", "CanonicalReferenceError"]
