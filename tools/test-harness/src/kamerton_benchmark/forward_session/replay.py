"""Shared replay helpers for forward-session nonce freshness and history custody."""

from pathlib import Path

from ..adaptive.adaptive_history import verify_change_identities
from ..adaptive.adaptive_history_replay import (
    verify_history,
    verify_history_census,
    verify_history_store,
)
from ..jsonio import (
    BenchmarkError,
    JsonObject,
    load_json,
    require_array,
    require_object,
)
from ..publication.wall_observation import (
    SESSION_PREPARATION_BASIS,
    wall_interval,
)


def verify_fresh_session(
    root: Path, sample: JsonObject, nonces: set[str], window: tuple[int, int]
) -> None:
    """A fresh session nonce, and preparation before its OPEN, inside the point's window."""
    started, completed = window
    directory = root / "samples" / str(sample["sample_id"])
    trace = load_json(directory / "session-trace.json", "session trace", canonical=True)
    first = require_object(require_array(trace["exchanges"], "exchanges")[0], "READY")
    nonce = str(require_object(first["session_binding"], "binding")["session_id"])
    if nonce in nonces:
        raise BenchmarkError("BENCH_SESSION_REPLAY", "independent session nonce repeated")
    nonces.add(nonce)
    prep = require_object(sample["preparation_to_ready"], "preparation observation")
    prep_start, prep_end = wall_interval(prep)
    open_start, open_end = wall_interval(first["wall_observation"])
    if (
        prep["basis"] != SESSION_PREPARATION_BASIS
        or not started <= prep_start <= open_start <= open_end == prep_end <= completed
    ):
        raise BenchmarkError(
            "BENCH_SESSION_REPLAY", "preparation did not precede launch/OPEN boundary"
        )


def verify_history_chain(
    root: Path, raw: JsonObject, profile: JsonObject, metadata: JsonObject
) -> Path:
    """Authenticate same-attempt identities and the retained predecessor chain."""
    verify_change_identities(raw, profile, metadata)
    history = require_array(metadata["prior_measurements"], "all previous measurements")
    store_root = verify_history_store(root, metadata)
    verify_history_census(
        {**metadata, "history_store_root": str(store_root)}, history, str(metadata["attempt_id"])
    )
    verify_history(
        store_root,
        history,
        str(metadata["scope_sha256"]),
        original_store_root=str(metadata["history_store_root"]),
    )
    if metadata["comparison"] is not None:
        raise BenchmarkError("BENCH_SESSION_REPLAY", "a baseline session point has no comparison")
    return store_root
