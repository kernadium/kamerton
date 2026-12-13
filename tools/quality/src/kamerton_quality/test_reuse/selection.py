"""Whether an ordinary test command selects the same tests, configured alike, as its covered run.

The reuse matcher in coverage_observations authenticates the executable, environment, context
and covered result; this package compares only the two argument lists.
"""

from __future__ import annotations

from collections.abc import Sequence

_PYTHON_COVERAGE_FORMS = (
    ["-m", "coverage", "run", "--rcfile=spec/coverage/python.coveragerc", "-m"],
    ["-m", "coverage", "run", "--append", "--rcfile=spec/coverage/python.coveragerc", "-m"],
)


def _without(arguments: Sequence[str], declared: Sequence[str]) -> list[str] | None:
    """The arguments without the one declared run of them, or None when it is not there once."""
    if not declared:
        return list(arguments)
    width = len(declared)
    starts = [
        index
        for index in range(len(arguments) - width + 1)
        if list(arguments[index : index + width]) == list(declared)
    ]
    if len(starts) != 1:
        return None
    return [*arguments[: starts[0]], *arguments[starts[0] + width :]]


def same_python_selection(
    actual: tuple[str, ...],
    covered: list[str],
    declared: tuple[tuple[str, ...], tuple[str, ...]] = ((), ()),
) -> bool:
    """Compare the exact pytest selection and the two already-supported coverage forms.

    The only accepted differences are the entry's declared ones, each present exactly once:
    arguments only the ordinary row has, and arguments only the covered row has.
    """
    ordinary_only, covered_only = declared
    ordinary = _without(actual[actual.index("pytest") + 1 :], ordinary_only)
    coverage = _without(covered[covered.index("pytest") + 1 :], covered_only)
    return (
        actual[1 : actual.index("pytest")] == ("-m",)
        and ordinary is not None
        and ordinary == coverage
        and covered[1 : covered.index("pytest")] in _PYTHON_COVERAGE_FORMS
    )


__all__ = ["same_python_selection"]
