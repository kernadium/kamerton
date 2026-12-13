"""The one Triton compile option that every python_triton kernel launch passes explicitly.

Every python_triton launch retains its existing explicit prohibition on implicit floating-point
contraction. Without the option, the pinned AMD backend resolves ``enable_fp_fusion`` from the
``TRITON_DEFAULT_FP_FUSION`` environment knob, default True, and LLVM then fuses fp32
multiply-add pairs. Passing the option at every launch fixes the executed contraction route in
source, independent of the environment; NUMERICS-001 makes that route evidence
(invariants[7]), which the engine's capability probes attest as ``STRICT_CONTRACTION_POLICY``.
"""

from typing import Final

# Triton compile option that forbids implicit contraction at every launch site.
STRICT_ENABLE_FP_FUSION: Final = False

__all__ = ["STRICT_ENABLE_FP_FUSION"]
