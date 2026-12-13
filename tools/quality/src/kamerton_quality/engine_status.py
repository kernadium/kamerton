"""Generate the non-authoritative registered-engine view from validated metadata."""

from __future__ import annotations

from pathlib import Path
from typing import cast
from urllib.parse import quote

from kamerton_smoke.envelope import EngineRegistryError, JsonObject, load_engine_rows

from .gate_registry import RegistryError


def _documentation_link(documents: JsonObject, field: str) -> str:
    reference = cast(str, documents[field])
    return f"[{field}](../{quote(reference, safe='/')})"


def _row_cells(row: JsonObject) -> tuple[str, ...]:
    identifier = cast(str, row["engine_id"])
    identifier = identifier.replace("`", "&#96;").replace("|", "&#124;")
    identifier = identifier.replace("\n", " ").replace("\r", " ")
    documents = cast(JsonObject, row["documentation"])
    return (
        f"`{identifier}`",
        cast(str, row["status"]),
        _documentation_link(documents, "build"),
        " / ".join(_documentation_link(documents, field) for field in ("status", "roadmap")),
        " / ".join(
            _documentation_link(documents, field)
            for field in ("limitations", "reproduction", "hardware", "help")
        ),
    )


def render_engine_status_markdown(repository_root: Path) -> str:
    """Project registry values only; never infer a route verdict from tests or capabilities."""
    try:
        rows = load_engine_rows(
            repository_root / "spec/engines.json", repository_root=repository_root
        )
    except EngineRegistryError as error:
        raise RegistryError(str(error)) from error
    lines = [
        "# Registered engine status (generated)",
        "",
        "Generated from the [engine registry](../spec/engines.json).",
        "Registry status is not a per-route numerical verdict, GPU instruction attestation,",
        "performance result or release authorization. Registration still selects quality gates",
        "and coverage ownership.",
        "",
        "| Engine | Registry status | Build and gates | Status and roadmap | Evidence guidance |",
        "|---|---|---|---|---|",
        *("| " + " | ".join(_row_cells(row)) + " |" for row in rows),
        "",
        f"Registered rows: {len(rows)}. This count is not a count of accepted execution routes.",
        "",
    ]
    return "\n".join(lines)


def check_generated_engine_status(repository_root: Path) -> None:
    """Require the committed view to match the current validated registry byte for byte."""
    expected = render_engine_status_markdown(repository_root).encode()
    generated = repository_root / "tools/engine-status.md"
    try:
        observed = generated.read_bytes()
    except OSError as error:
        raise RegistryError("generated engine-status document is unavailable") from error
    if observed != expected:
        raise RegistryError("generated engine-status document differs from engine registry")


__all__ = ["check_generated_engine_status", "render_engine_status_markdown"]
