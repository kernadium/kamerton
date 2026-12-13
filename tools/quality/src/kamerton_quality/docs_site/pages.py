"""Current product pages and typed registry-derived engine information."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

from .navigation import GROUPS, place_of_slug

SECTIONS = tuple(name for name, _ in GROUPS)
LAYOUTS = ("doc", "home", "wide")


@dataclass(frozen=True)
class Page:
    slug: str
    title: str
    section: str
    summary: str
    markdown: str
    lab_ids: tuple[str, ...] = ()
    fragment: str = ""
    layout: str = "doc"

    def __post_init__(self) -> None:
        if re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", self.slug) is None:
            raise ValueError("documentation route is not a safe local basename")
        if self.section not in SECTIONS:
            raise ValueError("documentation section is unknown")
        if self.layout not in LAYOUTS:
            raise ValueError("documentation layout is unknown: " + self.layout)
        if self.markdown and self.fragment:
            raise ValueError("a page is Markdown or an HTML fragment, never both: " + self.slug)


@dataclass(frozen=True)
class Engine:
    identity: str
    status: str
    readme_path: str = ""

    def __post_init__(self) -> None:
        if re.fullmatch(r"[a-z0-9][a-z0-9_]*", self.identity) is None:
            raise ValueError("engine identity is not a safe identifier")


def current_engines(root: Path) -> tuple[Engine, ...]:
    document = json.loads((root / "spec/engines.json").read_bytes())
    if not isinstance(document, dict) or set(document) != {"engines"}:
        raise ValueError("engine registry has an unknown shape")
    rows = document["engines"]
    if not isinstance(rows, list) or not rows:
        raise ValueError("engine registry is empty")
    engines: list[Engine] = []
    for row in rows:
        if (
            not isinstance(row, dict)
            or not isinstance(row.get("engine_id"), str)
            or not isinstance(row.get("status"), str)
        ):
            raise ValueError("engine row is incomplete")
        documentation = row.get("documentation")
        hardware_doc = documentation.get("hardware") if isinstance(documentation, dict) else None
        if not isinstance(hardware_doc, str) or not hardware_doc:
            raise ValueError("engine row lacks documentation.hardware: " + row["engine_id"])
        engines.append(Engine(row["engine_id"], row["status"], hardware_doc))
    if len({engine.identity for engine in engines}) != len(engines):
        raise ValueError("engine registry repeats an identity")
    return tuple(engines)


def content_pages(source: Path) -> tuple[Page, ...]:
    """Markdown pages: closed JSON metadata, a line of three dashes, then the body."""
    pages: list[Page] = []
    for path in sorted(source.glob("*.md")):
        metadata, separator, markdown = path.read_text(encoding="utf-8").partition("\n---\n")
        if not separator:
            raise ValueError("documentation page lacks its metadata boundary: " + path.name)
        record = json.loads(metadata)
        if (
            not isinstance(record, dict)
            or set(record) != {"title", "summary"}
            or any(not isinstance(value, str) or not value for value in record.values())
        ):
            raise ValueError("documentation metadata is incomplete: " + path.name)
        pages.append(
            Page(path.stem, record["title"], place_of_slug(path.stem), record["summary"], markdown)
        )
    if not pages or len({page.slug for page in pages}) != len(pages):
        raise ValueError("documentation pages are empty or repeated")
    return tuple(pages)


def source_identity(root: Path, inputs: tuple[Path, ...]) -> dict[str, str]:
    result: dict[str, str] = {}
    for path in sorted(inputs):
        if (
            not path.is_file()
            or any(parent.is_symlink() for parent in (path, *path.parents))
            or not path.resolve(strict=True).is_relative_to(root.resolve(strict=True))
        ):
            raise ValueError("documentation input escapes or is not a regular file")
        result[path.relative_to(root).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result
