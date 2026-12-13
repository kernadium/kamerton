"""What the development-selection tests share."""

from __future__ import annotations

from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[4]

# The Python engine components that rerun with verification. Named here, not derived from
# component paths, so a change of the rule shows up in the tests.
PYTHON_ENGINE_COMPONENTS = frozenset({"python_iree", "python_jax", "python_triton"})
