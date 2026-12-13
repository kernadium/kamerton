"""Kernel-owned compilation contracts, independent of the adapter that implements them."""

from collections.abc import Callable, Mapping
from typing import Protocol

import jax

type CompilerOption = str | bool | int | float


class CompiledProgram[**Parameters, Result](Protocol):
    """The ordinary JAX callable and its preserved lowering surface."""

    def __call__(
        self, *positional_arguments: Parameters.args, **keyword_arguments: Parameters.kwargs
    ) -> Result: ...

    def lower(
        self, *positional_arguments: Parameters.args, **keyword_arguments: Parameters.kwargs
    ) -> jax.stages.Lowered: ...


class ProgramCompiler(Protocol):
    def __call__[**Parameters, Result](
        self,
        function: Callable[Parameters, Result],
        *,
        static_argnames: str | tuple[str, ...] | None = None,
        compiler_options: Mapping[str, CompilerOption] | None = None,
    ) -> CompiledProgram[Parameters, Result]: ...
