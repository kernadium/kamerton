"""Retained RNG known-answer facade backed by the shared Python determinism leaf."""

from .known_answers import normal_known_answer_payload, permutation_known_answer_payload

__all__ = [
    "normal_known_answer_payload",
    "permutation_known_answer_payload",
]
