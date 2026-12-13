"""Canonical-reference implementation.

The package root is deliberately inert, like the runner and diagnostics facades: importing a
narrow contract leaf runs only that leaf's own dependencies, never graph, optimizer, evidence or
runner implementation. Public names are imported from their owning concern modules.
"""

__all__: list[str] = []
