"""Build-time documentation quality gates (reading ease, formula, level, and number parity)."""

from .level_parity import check_level_parity, page_differences
from .number_parity import check_rendered_number_parity, load_number_exceptions
from .readability import (
    PageReadability,
    ReadabilityFinding,
    check_glossary_readability,
    check_guided_readability,
    check_rendered_guided_readability,
    measure_guided_text,
    score_guided_page,
)
from .readability_extract import ReadabilityPolicy, load_readability_policy

__all__ = [
    "PageReadability",
    "ReadabilityFinding",
    "ReadabilityPolicy",
    "check_glossary_readability",
    "check_guided_readability",
    "check_level_parity",
    "check_rendered_guided_readability",
    "check_rendered_number_parity",
    "load_number_exceptions",
    "load_readability_policy",
    "measure_guided_text",
    "page_differences",
    "score_guided_page",
]
