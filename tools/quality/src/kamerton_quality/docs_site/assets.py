"""Static output: one stylesheet with checksum-named fonts, the figure library and licences.

Fonts and the figure library come from the pinned Node packages; a missing file stops the build.
Every generated file is named by its checksum, so a browser never mixes an old and a new copy.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from .bundle import checksum_name

# (package file, name the stylesheet uses)
_FONTS = (
    (
        "@fontsource-variable/inter/files/inter-latin-wght-normal.woff2",
        "inter-latin-wght-normal.woff2",
    ),
    (
        "@fontsource-variable/inter/files/inter-latin-wght-italic.woff2",
        "inter-latin-wght-italic.woff2",
    ),
    (
        "@fontsource/jetbrains-mono/files/jetbrains-mono-latin-400-normal.woff2",
        "jetbrains-mono-latin-400-normal.woff2",
    ),
    (
        "@fontsource/jetbrains-mono/files/jetbrains-mono-latin-600-normal.woff2",
        "jetbrains-mono-latin-600-normal.woff2",
    ),
    ("temml/dist/Temml.woff2", "Temml.woff2"),
)
# The figures use scales, selections and shapes only; these classic builds hold exactly those
# and nothing that loads data over the network.
_D3_PACKAGES = (
    "d3-array", "d3-color", "d3-interpolate", "d3-format", "d3-time", "d3-time-format",
    "d3-scale", "d3-selection", "d3-path", "d3-shape",
)  # fmt: skip
_ANIME_BUNDLE = "animejs/dist/bundles/anime.umd.min.js"
_LICENCES = (
    ("@fontsource-variable/inter/LICENSE", "inter-OFL.txt"),
    ("@fontsource/jetbrains-mono/LICENSE", "jetbrains-mono-OFL.txt"),
    ("temml/LICENSE", "temml-MIT.txt"),
    ("d3/LICENSE", "d3-ISC.txt"),
    ("animejs/LICENSE.md", "animejs-MIT.txt"),
)
_STYLESHEETS = ("site.css", "product.css", "labs.css")
_EXPLAINER_STYLESHEETS = (
    "explainer/player.css",
    "explainer/optim/optim.css",
    "explainer/optim/guide.css",
)
_FONT_URL = re.compile(r'url\("fonts/([\w.-]+\.woff2)"\)')


@dataclass(frozen=True)
class StaticAssets:
    files: dict[str, bytes]
    stylesheet: str
    init_script: str
    d3_script: str
    anime_script: str


def _package_file(node_modules: Path, relative: str) -> bytes:
    path = node_modules / relative
    if not path.is_file():
        raise ValueError("pinned documentation package file is missing: " + relative)
    return path.read_bytes()


def _stylesheet(source: Path, fonts: dict[str, str]) -> str:
    parts = [(source / "assets" / name).read_text(encoding="utf-8") for name in _STYLESHEETS]
    parts.extend(
        (source / "assets" / name).read_text(encoding="utf-8")
        for name in _EXPLAINER_STYLESHEETS
        if (source / "assets" / name).is_file()
    )
    parts.extend(
        path.read_text(encoding="utf-8")
        for path in sorted((source / "assets/figures").glob("*.css"))
    )
    # Every stylesheet is in this one file, so the figures' own imports of each other go.
    css = re.sub(r'^@import url\("[\w./-]+\.css"\);\s*$', "", "\n".join(parts), flags=re.MULTILINE)

    def font(match: re.Match[str]) -> str:
        if match.group(1) not in fonts:
            raise ValueError("stylesheet names a font the build does not ship: " + match.group(1))
        return f'url("{fonts[match.group(1)]}")'

    css = _FONT_URL.sub(font, css)
    remaining = [
        target
        for target in re.findall(r'url\("?(?!data:|#)([^")]+)"?\)', css)
        if target not in fonts.values()
    ]
    if remaining:
        raise ValueError(
            "stylesheet refers to files the build does not ship: " + ", ".join(remaining)
        )
    return css


def static_assets(source: Path, node_modules: Path, logo_svg: str) -> StaticAssets:
    files: dict[str, bytes] = {}
    fonts: dict[str, str] = {}
    for relative, name in _FONTS:
        payload = _package_file(node_modules, relative)
        published = "fonts/" + checksum_name(name.removesuffix(".woff2"), payload, ".woff2")
        files["assets/" + published] = payload
        fonts[name] = published
    css = _stylesheet(source, fonts).encode()
    stylesheet = "assets/" + checksum_name("site", css, ".css")
    files[stylesheet] = css
    init = (source / "assets/init.js").read_bytes()
    init_script = "assets/" + checksum_name("init", init, ".js")
    files[init_script] = init
    d3 = b"\n".join(
        _package_file(node_modules, f"{name}/dist/{name}.min.js") for name in _D3_PACKAGES
    )
    if b"fetch(" in d3:
        raise ValueError("the figure library would load data over the network")
    d3_script = "assets/vendor/" + checksum_name("d3-figures", d3, ".js")
    files[d3_script] = d3
    anime = _package_file(node_modules, _ANIME_BUNDLE)
    if b"fetch(" in anime:
        raise ValueError("the animation library would load data over the network")
    anime_script = "assets/vendor/" + checksum_name("anime", anime, ".js")
    files[anime_script] = anime
    for relative, name in _LICENCES:
        files["assets/licences/" + name] = _package_file(node_modules, relative)
    files["assets/icons/logo.svg"] = logo_svg.encode()
    return StaticAssets(files, stylesheet, init_script, d3_script, anime_script)
