"""The lazy data-type facade preserves the complete public surface without eager NumPy."""

import importlib

import pytest


def test_should_resolve_every_public_name_when_the_lazy_facade_is_consumed() -> None:
    # Given: the unchanged public data-type export roster.
    module = importlib.import_module("kamerton_canonical.data_type")
    # When: every existing export is actually requested from the lazy facade.
    resolved = {name: getattr(module, name) for name in module.__all__}
    # Then: no export is missing and directory inspection exposes exactly that public surface.
    assert resolved and all(value is not None for value in resolved.values())
    assert set(resolved) == set(module.__all__)
    assert dir(module) == sorted(module.__all__)


def test_should_refuse_an_unknown_name_when_the_closed_export_table_is_queried() -> None:
    # Given: a public facade, not an open-ended submodule forwarding mechanism.
    module = importlib.import_module("kamerton_canonical.data_type")
    # When: a caller asks for a name absent from its fixed public roster.
    # Then: normal Python attribute refusal is preserved instead of guessing a target module.
    with pytest.raises(AttributeError, match="no attribute 'unlisted_export'"):
        module.__getattr__("unlisted_export")
