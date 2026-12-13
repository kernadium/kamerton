"""CMake-only adapter for the existing shared configured native source capture."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from kamerton_smoke.native_probe_inputs import SOURCE_IDENTITY_TEMPLATE, configured_probe_source


def main() -> None:
    """Render the private generated header from the exact selected target list."""
    _, repository, profile, compiled_manifest, output = sys.argv
    root = Path(repository)
    compiled = tuple(Path(compiled_manifest).read_text(encoding="utf-8").splitlines())
    source, committed = configured_probe_source(root, profile, compiled)
    payload = json.dumps(source, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    template = root / SOURCE_IDENTITY_TEMPLATE
    header = template.read_text(encoding="utf-8").replace("@SOURCE_JSON@", payload)
    header = header.replace("@SOURCE_COMMITTED@", "true" if committed else "false")
    target = Path(output)
    if not target.exists() or target.read_text(encoding="utf-8") != header:
        target.write_text(header, encoding="utf-8")


if __name__ == "__main__":
    main()
