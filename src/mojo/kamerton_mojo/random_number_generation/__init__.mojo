"""Independent counter-based random-number-generation concern."""

from kamerton_mojo.random_number_generation.errors import RandomInputError
from kamerton_mojo.random_number_generation.philox import (
    construct_stream,
    generate_words,
    uniform_fraction,
    RandomStream,
    WordOffset,
)
