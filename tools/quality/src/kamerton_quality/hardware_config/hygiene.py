"""Publication hygiene checks for hardware configuration text fields.

Scans object keys and string values in hardware configuration documents for host machine paths.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping

from .errors import HardwareConfigFinding

_MACHINE_ROOTS = "opt|home|root|Users|tmp|mnt|media|srv"
_MACHINE_PATH = re.compile(
    r"(?:(?<=file://)|(?<=-[A-Za-z])|(?<![\w.\-/~$}%]))"
    rf"(?:/(?:{_MACHINE_ROOTS})/|[A-Za-z]:(?:\\{{1,2}}|/)(?=[\w.$%-]))"
    r"[^\s\"'`<>()\[\]{},;|*]*"
)


def _iter_strings(node: object, pointer: str) -> Iterator[tuple[str, str]]:
    if isinstance(node, str):
        yield pointer, node
    elif isinstance(node, Mapping):
        for key, value in node.items():
            key_text = str(key)
            child = f"{pointer}/{key_text}" if pointer else key_text
            yield f"{child} (key)", key_text
            yield from _iter_strings(value, child)
    elif isinstance(node, list):
        for index, item in enumerate(node):
            yield from _iter_strings(item, f"{pointer}[{index}]")


def hygiene_findings(document: object, relative_path: str) -> tuple[HardwareConfigFinding, ...]:
    """Scan every object key and string value in a JSON document for host machine paths."""

    findings: list[HardwareConfigFinding] = []
    for pointer, text in _iter_strings(document, ""):
        findings.extend(
            HardwareConfigFinding(
                "error",
                "HW_HYGIENE_MACHINE_PATH",
                relative_path,
                f"{pointer}: forbidden machine path '{match.group()}'",
            )
            for match in _MACHINE_PATH.finditer(text)
        )
    return tuple(findings)


__all__ = ["hygiene_findings"]
