"""Consume the family's exact retained OPT-STATE-001 table words, never regenerate."""

from kamerton_python_shared.optimizer.state.q8_codebook import (
    SIGNED_CODEBOOK_SHA256,
    SIGNED_CODEBOOK_WORDS,
    UNSIGNED_CODEBOOK_SHA256,
    UNSIGNED_CODEBOOK_WORDS,
)

__all__ = [
    "SIGNED_CODEBOOK_SHA256",
    "SIGNED_CODEBOOK_WORDS",
    "UNSIGNED_CODEBOOK_SHA256",
    "UNSIGNED_CODEBOOK_WORDS",
]
