"""Borrow the pinned compiler module through its actual narrow external API."""

from importlib.metadata import version
from typing import Protocol, cast

_COMPILER_VERSION = "3.14.0"


class NativeCompilerModule(Protocol):
    """The vendor compile_str function; no project compiler replacement."""

    def compile_str(self, source: str, *, extra_args: list[str]) -> bytes: ...


def compiler_api() -> NativeCompilerModule:
    """Validate the actual selected callable without compilation or device creation."""
    if version("iree-base-compiler") != _COMPILER_VERSION:
        raise RuntimeError("python_iree compiler differs from the selected existing exact version")
    import iree.compiler as module

    if not callable(getattr(module, "compile_str", None)):
        raise RuntimeError("selected IREE compiler has no compile_str API")
    return cast(NativeCompilerModule, module)
