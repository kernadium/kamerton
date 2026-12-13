"""Code blocks and formulas rendered at build time by the pinned Shiki and Temml.

Code comes either written in the page or quoted from the repository: a ``data-file`` block names
a file, a line of text that must occur exactly once in it (``data-anchor``) and a line count, so
moved or edited code stops the build instead of being misquoted. One Node process renders every
block and formula of the site; any failure stops the build.
"""

from __future__ import annotations

import html
import json
import re
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from .code_switch import example_input_paths
from .node_runtime import node_executable
from .shell import icon

_CODEBLOCK = re.compile(r'<figure class="codeblock"([^>]*)>(.*?)</figure>', re.DOTALL)
_PRE = re.compile(r"<pre\b[^>]*>\s*<code\b[^>]*>(.*?)</code>\s*</pre>", re.DOTALL)
_MARKDOWN_CODE = re.compile(
    r'<pre><code(?: class="language-([a-z0-9+#-]+)")?>(.*?)</code></pre>', re.DOTALL
)
_TEX_INLINE = re.compile(r'<span class="tex">(.*?)</span>', re.DOTALL)
_TEX_DISPLAY = re.compile(r'<div class="tex-display">(.*?)</div>', re.DOTALL)
_CAPTION = re.compile(r"<figcaption\b[^>]*>(.*?)</figcaption>", re.DOTALL)
_ATTRIBUTE = re.compile(r'([a-z-]+)="([^"]*)"')
_MARKDOWN_LANGUAGES = {"sh": "bash", "shell": "bash", "console": "bash", "py": "python", "": "text"}
_LABELS = {
    "python": "Python", "cpp": "C++", "csharp": "C#", "rust": "Rust", "julia": "Julia",
    "mojo": "Mojo", "bash": "Shell", "json": "JSON", "toml": "TOML", "yaml": "YAML",
    "text": "Text", "javascript": "JavaScript",
}  # fmt: skip
RENDERER = "tools/docs-site/build-tools/render.mjs"


@dataclass(frozen=True)
class Renderer:
    root: Path
    node_modules: Path


_QUOTED_FILE = re.compile(r'data-file="([^"]+)"')


def quoted_input_paths(root: Path) -> tuple[Path, ...]:
    """Every repository file a page or code-switch concept quotes code from."""
    pages = sorted((root / "tools/docs-site/content/pages").glob("*.html"))
    return tuple(
        sorted(
            {
                *(
                    root / name
                    for page in pages
                    for name in _QUOTED_FILE.findall(page.read_text(encoding="utf-8"))
                ),
                *example_input_paths(root),
            }
        )
    )


def _attributes(text: str) -> dict[str, str]:
    return {name: html.unescape(value) for name, value in _ATTRIBUTE.findall(text)}


def quote_lines(root: Path, relative: str, anchor: str, count: int) -> tuple[str, int]:
    """``count`` lines starting at the only line containing ``anchor``; (text, first line)."""
    path = root / relative
    if not path.is_file() or not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("quoted file is missing or outside the repository: " + relative)
    lines = path.read_text(encoding="utf-8").splitlines()
    hits = [index for index, line in enumerate(lines) if anchor in line]
    if len(hits) != 1:
        raise ValueError(f"{relative}: quote anchor found {len(hits)} times, not once: {anchor}")
    start = hits[0]
    if count < 1 or start + count > len(lines):
        raise ValueError(f"{relative}: quote of {count} lines runs past the file end")
    return "\n".join(lines[start : start + count]), start + 1


def _markdown_blocks(body: str) -> str:
    """Turn Markdown's plain code into the site's code-block figures."""

    def replace(match: re.Match[str]) -> str:
        language = match.group(1) or ""
        language = _MARKDOWN_LANGUAGES.get(language, language)
        code = match.group(2)
        return (
            f'<figure class="codeblock" data-lang="{language}">'
            f"<pre><code>{code}</code></pre></figure>"
        )

    return _MARKDOWN_CODE.sub(replace, body)


class _Job:
    def __init__(self, renderer: Renderer) -> None:
        self.renderer = renderer
        self.code: list[dict[str, object]] = []
        self.tex: list[dict[str, object]] = []
        self.quotes: dict[str, tuple[str, int, str]] = {}

    def collect(self, slug: str, body: str) -> str:
        body = _markdown_blocks(body)
        for index, match in enumerate(_CODEBLOCK.finditer(body)):
            attributes = _attributes(match.group(1))
            identity = f"{slug}:{index}"
            if "data-file" in attributes:
                text, first = quote_lines(
                    self.renderer.root,
                    attributes["data-file"],
                    attributes["data-anchor"],
                    int(attributes["data-count"]),
                )
                self.quotes[identity] = (attributes["data-file"], first, text)
            else:
                code = _PRE.search(match.group(2))
                if code is None:
                    raise ValueError(f"{slug}: code block {index} has no <pre><code>")
                text = html.unescape(code.group(1)).strip("\n")
            self.code.append(
                {"id": identity, "lang": attributes.get("data-lang", "text"), "text": text}
            )
        for kind, pattern in (("i", _TEX_INLINE), ("d", _TEX_DISPLAY)):
            for index, match in enumerate(pattern.finditer(body)):
                self.tex.append(
                    {
                        "id": f"{slug}:{kind}{index}",
                        "tex": html.unescape(match.group(1)),
                        "display": kind == "d",
                    }
                )
        return body

    def run(self) -> dict[str, dict[str, str]]:
        if not self.code and not self.tex:
            return {"code": {}, "tex": {}}
        result = subprocess.run(
            (
                node_executable(self.renderer.root),
                str(self.renderer.root / RENDERER),
                str(self.renderer.node_modules),
            ),
            input=json.dumps({"code": self.code, "tex": self.tex}),
            capture_output=True,
            text=True,
            check=False,
            timeout=300,
        )
        if result.returncode:
            raise ValueError("code and formula rendering failed: " + result.stderr.strip()[-600:])
        rendered: dict[str, dict[str, str]] = json.loads(result.stdout)
        return rendered


def _code_bar(language: str, caption: str) -> str:
    return (
        f'<div class="code-bar">{icon("file", "icon code-file-icon")}'
        f'<div class="code-meta">{caption}</div>'
        f'<span class="code-lang">{html.escape(_LABELS.get(language, language))}</span>'
        '<button class="code-copy" type="button" aria-label="Copy code" data-copy>'
        f"{icon('copy')}{icon('check')}</button></div>"
    )


def _quote_caption(caption: str, quote: tuple[str, int, str]) -> str:
    relative, first, text = quote
    last = first + text.count("\n")
    path = html.escape(relative).replace("/", "/<wbr>")
    lines = f"lines {first}\u2013{last}"
    return (
        f'<span class="code-file">{path}</span>{caption}'
        f'<span class="code-lines"> \u00b7 {lines}</span>'
    )


def _place(slug: str, body: str, rendered: Mapping[str, Mapping[str, str]], job: _Job) -> str:
    counter = iter(range(1 << 30))

    def code(match: re.Match[str]) -> str:
        identity = f"{slug}:{next(counter)}"
        attributes = _attributes(match.group(1))
        language = attributes.get("data-lang", "text")
        caption_match = _CAPTION.search(match.group(2))
        caption = caption_match.group(1) if caption_match else ""
        if identity in job.quotes:
            caption = _quote_caption(caption, job.quotes[identity])
        lines = rendered["code"][identity]
        numbered = " numbered" if lines.count('class="line"') > 1 else ""
        start = job.quotes[identity][1] - 1 if identity in job.quotes else 0
        extra = "".join(
            f' {key}="{html.escape(attributes[key], quote=True)}"'
            for key in ("data-engine", "data-engine-label")
            if key in attributes
        )
        return (
            f'<figure class="codeblock hl-shiki" data-lang="{html.escape(language)}"{extra}>'
            f"{_code_bar(language, caption)}"
            f'<pre class="code-pre{numbered}" tabindex="0"><code style="counter-reset: ln {start}">'
            f"{lines}</code></pre></figure>"
        )

    body = _CODEBLOCK.sub(code, body)
    for kind, pattern, tag in (("i", _TEX_INLINE, "span"), ("d", _TEX_DISPLAY, "div")):
        body = _place_formulas(body, pattern, _FormulaPlace(slug, kind, tag), rendered["tex"])
    return body


@dataclass(frozen=True)
class _FormulaPlace:
    slug: str
    kind: str
    tag: str


def _place_formulas(
    body: str, pattern: re.Pattern[str], place: _FormulaPlace, formulas: Mapping[str, str]
) -> str:
    numbers = iter(range(1 << 30))
    css = "tex" if place.kind == "i" else "tex-display"

    def formula(_match: re.Match[str]) -> str:
        mathml = _radicals(formulas[f"{place.slug}:{place.kind}{next(numbers)}"])
        return f'<{place.tag} class="{css}">{mathml}</{place.tag}>'

    return pattern.sub(formula, body)


def _radicals(mathml: str) -> str:
    """Chromium draws no stretchy radical without a MATH font: a radical glyph and a CSS bar."""
    mathml = re.sub(
        r"<msqrt\b[^>]*>",
        '<mrow class="sqrt"><mo class="rad" stretchy="false" lspace="0" rspace="0">\u221a</mo>'
        '<mrow class="sqrt-body">',
        mathml,
    )
    return mathml.replace("</msqrt>", "</mrow></mrow>")


def render_bodies(renderer: Renderer, bodies: Mapping[str, str]) -> dict[str, str]:
    """Every page body with its code highlighted and its formulas as MathML."""
    job = _Job(renderer)
    collected = {slug: job.collect(slug, body) for slug, body in bodies.items()}
    rendered = job.run()
    return {slug: _place(slug, body, rendered, job) for slug, body in collected.items()}
