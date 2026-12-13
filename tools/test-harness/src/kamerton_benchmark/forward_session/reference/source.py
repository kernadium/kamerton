"""Source-closure provenance for committed and cached forward reference answers."""

from __future__ import annotations

import functools
import importlib.metadata
from pathlib import Path

import kamerton_canonical
from kamerton_canonical.configuration import source_closure

from ...jsonio import JsonObject, JsonValue, canonical_json_bytes, read_regular_file, sha256_bytes

CANONICAL_PACKAGE = Path("canonical-reference/src/kamerton_canonical")
FORWARD_SESSION_PACKAGE = Path("tools/test-harness/src/kamerton_benchmark/forward_session")


@functools.cache
def reference_source() -> JsonObject:
    """The imported forward-answer producer modules and numerical libraries."""
    package = Path(str(kamerton_canonical.__file__)).resolve().parent
    forward_session = Path(__file__).resolve().parents[1]
    return _source_closure(package, forward_session)


def reference_source_at(root: Path) -> JsonObject:
    """Read source evidence from the audited checkout, not from the imported producer."""
    root = root.resolve(strict=True)
    return _source_closure(root / CANONICAL_PACKAGE, root / FORWARD_SESSION_PACKAGE)


def _source_closure(package: Path, forward_session: Path) -> JsonObject:
    sources = (
        forward_session / "reference/source.py",
        forward_session / "reference_answer.py",
        forward_session / "reference_examples.py",
    )
    for required in (package, *sources):
        if required.resolve(strict=True) != required:
            raise ValueError(f"source evidence must not traverse a symlink: {required}")
    entries = (
        *source_closure.imported_canonical_modules(package, sources),
        "kamerton_canonical.runner.suite.suite_authority",
    )
    rows: list[JsonValue] = [
        [path.relative_to(package).as_posix(), sha256_bytes(read_regular_file(path))]
        for path in source_closure.canonical_source_closure(package, entries)
    ]
    return {
        "package": "kamerton_canonical",
        "file_count": len(rows),
        "sha256": sha256_bytes(canonical_json_bytes(rows)),
        "basis": "sha256 of the sorted [relative path, sha256] list of every imported .py file",
        "numpy": importlib.metadata.version("numpy"),
        "mpmath": importlib.metadata.version("mpmath"),
    }
