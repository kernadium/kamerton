"""Shared explainer player stability, caption paging, tooltip clamping, and fullscreen tests."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

from kamerton_quality.docs_site.build import products
from kamerton_quality.docs_site.node_runtime import node_executable

from tools.quality.tests.docs_site.build_test_support import (
    REPO_ROOT,
    create_docs_repository,
)

_BROWSER_SCRIPTS = (
    REPO_ROOT / "tools/docs-site/build-tools/browser-cdp.mjs",
    REPO_ROOT / "tools/docs-site/build-tools/smoke.mjs",
    REPO_ROOT / "tools/docs-site/build-tools/scroll-check.mjs",
    REPO_ROOT / "tools/docs-site/build-tools/player-check.mjs",
)
_PAGE_SCRIPT_RE = re.compile(r'<script src="(assets/page\.[0-9a-f]+\.js)">')
_FILM_PAGES = ("watch-inference.html", "watch-training.html")


def test_should_parse_browser_scripts_when_checked_with_node() -> None:
    # Given: the four browser scripts used to check the generated site.
    node = node_executable(REPO_ROOT)
    for script in _BROWSER_SCRIPTS:
        # When: Node parses the script without running a browser.
        syntax = subprocess.run(
            (node, "--check", str(script)),
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        # Then: the script parses without a syntax error.
        assert syntax.returncode == 0, f"{script.name}: {syntax.stdout}{syntax.stderr}"


def test_should_bundle_shared_player_fixes_into_both_films_when_site_is_built(
    tmp_path: Path,
) -> None:
    # Given: a synthetic docs repository built with the shared explainer player assets.
    repository = create_docs_repository(tmp_path / "repo")
    # When: the site builder compiles the shared stylesheet and both film classic bundles.
    built = products(repository)
    css_assets = [
        payload.decode("utf-8")
        for name, payload in built.items()
        if name.startswith("assets/site.") and name.endswith(".css")
    ]
    inference_html = built["watch-inference.html"].decode("utf-8")
    training_html = built["watch-training.html"].decode("utf-8")
    film_bundles: dict[str, str] = {}
    for page_name in _FILM_PAGES:
        match = _PAGE_SCRIPT_RE.search(built[page_name].decode("utf-8"))
        assert match is not None, f"{page_name}: missing page bundle script"
        film_bundles[page_name] = built[match.group(1)].decode("utf-8")
    # Then: both film pages load shared CSS and JS with cover, caption, tip, and fullscreen fixes.
    assert len(css_assets) == 1
    css = css_assets[0]
    assert ".xp-cover { position: absolute; inset: 0; z-index: 4;" in css
    assert ".xp-big-ico { width: 42%; height: 42%; margin-left: 6%; pointer-events: none; }" in css
    assert ".xp.has-cover :is(.xg-hud, .xg-recap, .xg-bridge)" in css
    assert "--xp-sub-dock-h:" in css
    assert '.xp-sub[data-sub="off"]' in css
    assert ".xp-sub[hidden]" not in css
    assert "max-width: min(100%, 34ch);" in css
    assert ".xp:fullscreen, .xp:-webkit-full-screen" in css
    assert "explainer-inference" in inference_html and "explainer-training" in training_html
    assert len(film_bundles) == len(_FILM_PAGES)
    for page_name, source in film_bundles.items():
        assert "xp-btn-full" in source, page_name
        assert "positionTip" in source, page_name
        assert "tip.style.left" in source, page_name
        assert "tip.style.transform" not in source, page_name
        assert "tip.dataset.side" in source, page_name
        assert "sub.dataset.sub" in source, page_name
        assert "ensureCapChunks" in source, page_name
        assert "syncTermPopHost" in source, page_name
