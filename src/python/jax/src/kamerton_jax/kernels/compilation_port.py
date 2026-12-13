"""Kernel-owned callable interface to the existing launch-policy compilation adapter.

Graph orchestration borrows this interface, not backend policy implementation. The callable
is the unchanged adapter function itself: no extra compiler, retry, numerical option or wrapper.
"""

from kamerton_jax._internal import compilation
from kamerton_jax.kernels.compilation_types import ProgramCompiler


def program_compiler() -> ProgramCompiler:
    """Borrow the one actual adapter, keeping implementation and cache admission backend-owned."""
    return compilation.compile_program


compile_program = program_compiler()
