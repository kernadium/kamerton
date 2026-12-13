"""Triton host adapter to the shared leaf's PRNG-001 explicit-neuron-reset normal sampler."""

from __future__ import annotations

from dataclasses import dataclass, field

from kamerton_python_shared import random_number_generation as _shared_random


@dataclass(frozen=True, slots=True)
class NeuronResetNormalSampler:
    """Triton-facing owner of the shared revision-1 sampler at explicit-neuron-reset addresses.

    PRNG-001 explicit_neuron_reset.materialization reuses the unchanged revision-1 bounded
    Marsaglia sampler (acceptance, 256-attempt window, lanes, strict log32/div32/sqrt32 and
    exhaustion refusal) with only stream_id and block_counter taken from the reset address.
    PRNG-001 implementation_sharing.default forbids retyping that mechanism in a same-family
    engine, so it stays in the shared Python-family leaf. Triton owns every explicit input: the key
    from the authenticated initialization record, the slice generation, the role's matrix ordinal
    and the selected element's row-major block_counter.
    """

    _normal_math: _shared_random.CanonicalNormalMath = field(
        init=False,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        object.__setattr__(self, "_normal_math", _shared_random.CanonicalNormalMath())

    def sample_bits(
        self,
        key: int,
        neuron_reset_generation: int,
        random_matrix_ordinal: int,
        element_index: int,
    ) -> int:
        """Return one explicit-neuron-reset normal as its exact binary32 payload."""

        value = _shared_random.explicit_neuron_reset_normal_conversion(
            key=key,
            neuron_reset_generation=neuron_reset_generation,
            random_matrix_ordinal=random_matrix_ordinal,
            element_index=element_index,
            normal_math=self._normal_math,
        )
        return _shared_random.binary32_bits(value)


__all__ = ["NeuronResetNormalSampler"]
