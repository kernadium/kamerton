"""Read the literal rows of a parametrized test, to hold them equal to the registry they cover.

The test-contract audit requires every parametrize call to carry literal pytest.param rows with
literal ids. Where the rows stand for a registry (every view class, every executor seam), a guard
test compares the literal row values with the registry, so a registry entry added later cannot
silently escape the parametrized test.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import cast


def parametrized_values(test: Callable[..., object], argument: str) -> tuple[object, ...]:
    """Return the ``argument`` values of the one parametrize mark of ``test`` that names it."""

    marks = [
        mark
        for mark in getattr(test, "pytestmark", ())
        if mark.name == "parametrize" and argument in _argument_names(mark.args[0])
    ]
    if len(marks) != 1:
        raise AssertionError(f"{test.__name__} has {len(marks)} parametrize marks for {argument}")
    index = _argument_names(marks[0].args[0]).index(argument)
    return tuple(row.values[index] for row in marks[0].args[1])


def _argument_names(names: object) -> tuple[str, ...]:
    if isinstance(names, str):
        return tuple(name.strip() for name in names.split(","))
    return tuple(str(name) for name in cast(tuple[object, ...], names))


__all__ = ["parametrized_values"]
