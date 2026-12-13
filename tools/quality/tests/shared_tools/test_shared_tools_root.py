"""Shared install placement is portable without weakening locator identity checks."""

from pathlib import Path

import pytest
from kamerton_build import execution, shared_tools

from tools.quality.tests.shared_tools.shared_tools_support import quality_environment


def test_should_use_user_cache_when_no_install_or_override_exists(tmp_path: Path) -> None:
    # Given: a new checkout and the user's selected cache location.
    checkout = tmp_path / "checkout"
    cache = tmp_path / "user-cache"
    # When: setup selects its shared install root.
    selected = shared_tools._shared_tools_root(checkout, {"XDG_CACHE_HOME": str(cache)})
    # Then: no development-machine path or in-checkout install is required.
    assert selected == cache / "kamerton/tools"


def test_should_reuse_authenticated_root_when_a_current_install_is_already_linked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: an immutable current-lock install already shared by this checkout.
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    quality_environment(monkeypatch, checkout)
    expected = (checkout / ".venv").readlink().parent.parent
    # When: a child has no caller cache variable.
    selected = shared_tools._shared_tools_root(checkout, {})
    # Then: it discovers exactly the authenticated shared root, preserving existing guards.
    assert selected == expected


def test_should_prefer_explicit_root_when_a_valid_install_already_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: an existing authenticated install and a deliberate new setup location.
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    quality_environment(monkeypatch, checkout)
    configured = tmp_path / "other-tools"
    # When: setup receives the override through its closed front-door environment.
    monkeypatch.setenv("KAMERTON_SHARED_TOOLS_ROOT", str(configured))
    child = execution.caller_environment()
    selected = shared_tools._shared_tools_root(checkout, child)
    # Then: the explicit location wins, without relabelling the old install's identity.
    assert selected == configured


@pytest.mark.parametrize(
    "configured",
    [
        pytest.param("", id="empty"),
        pytest.param("relative", id="relative"),
        pytest.param("inside", id="inside-checkout"),
    ],
)
def test_should_refuse_root_when_override_is_relative_or_inside_checkout(
    tmp_path: Path, configured: str
) -> None:
    # Given: an invalid override that must not silently fall back to a machine default.
    checkout = tmp_path / "checkout"
    value = str(checkout / "tools") if configured == "inside" else configured
    # When: setup selects its install placement.
    # Then: the override is refused.
    with pytest.raises(shared_tools.SharedToolError, match="absolute and outside"):
        shared_tools._shared_tools_root(checkout, {"KAMERTON_SHARED_TOOLS_ROOT": value})
    # Then: no invalid location was accepted or created.


def test_should_ignore_unrecorded_locator_when_selecting_a_new_install_root(tmp_path: Path) -> None:
    # Given: a dangling locator without an authenticated immutable install.
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    (checkout / ".venv").symlink_to(tmp_path / "missing/python-quality/invalid")
    cache = tmp_path / "cache"
    # When: setup selects a root without trusting that incomplete locator.
    selected = shared_tools._shared_tools_root(checkout, {"XDG_CACHE_HOME": str(cache)})
    # Then: the portable new-install default is used, not the unrecorded target.
    assert selected == cache / "kamerton/tools"
