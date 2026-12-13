"""Bounded disposable follow snapshots, not an ever-growing event ledger."""

from __future__ import annotations

from pathlib import Path

from ..jsonio import (
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    load_json,
    require_array,
    require_object,
    require_string,
    sha256_bytes,
    validate_public_document,
)
from .store import FileStore

READINESS_INTERVAL_SECONDS = 30
POLL_INTERVAL_SECONDS = 1


class WatchCursor:
    """Keep just one snapshot digest; unchanged polls emit nothing."""

    def __init__(self) -> None:
        self._last_digest: str | None = None
        self._sequence = 0

    def changed_events(self, events: list[JsonObject]) -> list[JsonObject]:
        snapshot: list[JsonValue] = list(events)
        digest = sha256_bytes(canonical_json_bytes(snapshot))
        if digest == self._last_digest:
            return []
        self._last_digest = digest
        for event in events:
            event["sequence"] = self._sequence
            self._sequence += 1
        return events


def watch_events(
    store: FileStore, repository_root: Path, readiness: JsonObject
) -> list[JsonObject]:
    """Project a disposable current snapshot; no event becomes store authority."""
    state = store.load_queue()
    runner_active = store.runner_is_active()
    events: list[JsonObject] = [
        {
            "schema": "kamerton.benchmark-event/v1",
            "kind": "queue_revised",
            "sequence": 0,
            "authoritative": False,
            "queue_id": state["queue_id"],
            "revision": state["revision"],
        }
    ]
    for path in sorted(store.attempts_path.glob("*.json")):
        attempt = load_json(path, "terminal attempt", canonical=True)
        disposition = attempt["status"]
        events.append(
            {
                "schema": "kamerton.benchmark-event/v1",
                "kind": "attempt_terminal",
                "sequence": len(events),
                "authoritative": False,
                "attempt_id": attempt["attempt_id"],
                "job_id": attempt["job_id"],
                "disposition": disposition,
            }
        )
    for job in store.jobs():
        for value in require_array(job["cells"], "cells"):
            cell = require_object(value, "cell")
            if cell["state"] == "running" and not store.attempt_is_terminal(
                require_string(cell["attempt_id"], "attempt")
            ):
                events.append(
                    {
                        "schema": "kamerton.benchmark-event/v1",
                        "kind": "running_attempt",
                        "sequence": len(events),
                        "authoritative": False,
                        "job_id": job["job_id"],
                        "cell_id": cell["cell_id"],
                        "attempt_id": cell["attempt_id"],
                        "cancel_requested": job["cancel_requested"],
                        "runner_active": runner_active,
                        "execution_state": "running" if runner_active else "interrupted",
                    }
                )
    events.append(
        {
            "schema": "kamerton.benchmark-event/v1",
            "kind": "readiness_observed",
            "sequence": len(events),
            "authoritative": False,
            "readiness": readiness,
        }
    )
    for event in events:
        validate_public_document(repository_root, "event.schema.json", event)
    return events
