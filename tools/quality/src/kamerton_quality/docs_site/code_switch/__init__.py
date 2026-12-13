"""Site-wide language and engine code switch generated from the engine catalog."""

from .catalog import code_catalog_data, code_switch_header, language_for_family
from .examples import (
    example_input_paths,
    expand_code_examples,
    load_code_examples,
    validate_code_examples,
)

__all__ = [
    "code_catalog_data",
    "code_switch_header",
    "example_input_paths",
    "expand_code_examples",
    "language_for_family",
    "load_code_examples",
    "validate_code_examples",
]
