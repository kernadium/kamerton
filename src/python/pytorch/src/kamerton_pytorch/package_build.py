"""The source checkout and fixture declarations belonging to the imported eager package."""

from pathlib import Path

from kamerton_canonical.runner.protocol.protocol_records import (
    expand_authenticated_selftest_inventory,
)
from kamerton_python_shared.selftest.case_sources import read_selftest_inventory
from kamerton_python_shared.selftest.declared_roster import declared_fixture_roster

from .routes import EAGER_ROUTES

SOURCE_ROOTS = ("canonical-reference/src", "src/python/pytorch/src", "src/python/shared/src")


def source_checkout() -> Path:
    """A caller's working directory or a foreign package cannot supply these identities."""
    module = Path(__file__).resolve()
    for parent in module.parents:
        if (parent / "spec/python-package-layout.json").is_file() and (
            parent / "src/python/pytorch/src/kamerton_pytorch/package_build.py"
        ) == module:
            return parent
    raise ValueError("authenticated PyTorch operations require the package's source checkout")


def build_fixture_roster() -> bytes:
    root = source_checkout()
    return declared_fixture_roster(
        root,
        SOURCE_ROOTS,
        read_selftest_inventory(root),
        EAGER_ROUTES,
        expand=expand_authenticated_selftest_inventory,
    )
