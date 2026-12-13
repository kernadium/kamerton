"""Strict hash-lock projection shared by setup and the bootstrap admission path."""

from __future__ import annotations

import re
from pathlib import Path
from urllib.parse import unquote, urlsplit

from .registry import BuildError

_ROW = re.compile(
    r"^([a-z0-9-]+)(?:==([^\s]+)| @ (https://[^\s]+)) \\\n    --hash=sha256:([0-9a-f]{64})$",
    re.MULTILINE,
)


def _url_version(name: str, url: str) -> str:
    filename = unquote(urlsplit(url).path).rsplit("/", 1)[-1]
    fields = filename.split("-")
    if not fields[4:5] or not filename.endswith(".whl") or fields[0].replace("_", "-") != name:
        raise BuildError(f"Direct hash lock requires a matching wheel filename: {name}", 2)
    return fields[1]


def pinned_archives(path: Path) -> dict[str, tuple[str, str]]:
    """Return the version and required archive digest for each unique distribution."""
    text = path.read_text()
    records = _ROW.findall(text)
    residue = "\n".join(
        line
        for line in _ROW.sub("", text).splitlines()
        if line.strip() and not line.startswith("#")
    )
    if residue or not records or len(records) != len({row[0] for row in records}):
        raise BuildError(f"Malformed/duplicate hash-locked package inventory: {path}", 2)
    return {
        name: (pinned or _url_version(name, url), digest) for name, pinned, url, digest in records
    }


def versions(path: Path) -> dict[str, str]:
    return {name: version for name, (version, _digest) in pinned_archives(path).items()}
