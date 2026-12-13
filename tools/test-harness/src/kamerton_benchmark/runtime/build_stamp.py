"""A .NET build records the source it was built from; plan preparation and tests check it.

The .NET assemblies embed no revision (deterministic builds), so a runner cannot say what it was
built from. The build step writes one small stamp per engine after its last build row: the
consumed-input tree the plan would capture now, and the digest of the bound outputs. A later
reader refuses a missing stamp, outputs that changed since the stamp, and a stamp whose tree is not
the current one.
"""

from __future__ import annotations

from pathlib import Path
from typing import cast

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    load_json,
    require_string,
    sha256_bytes,
)

SCHEMA = "kamerton.dotnet-build-stamp/v1"
STAMP_DIRECTORY = Path("build/dotnet/source-stamps")


def stamp_path(root: Path, engine_id: str) -> Path:
    return root / STAMP_DIRECTORY / f"{engine_id}.json"


def _outputs_sha256(outputs: list[JsonObject]) -> str:
    return sha256_bytes(canonical_json_bytes(cast(JsonValue, outputs)))


def write_build_stamp(root: Path, engine_id: str, tree: str, outputs: list[JsonObject]) -> Path:
    """Record that these outputs were just built from the consumed-input tree ``tree``."""
    path = stamp_path(root, engine_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    document: JsonObject = {
        "schema": SCHEMA,
        "engine_id": engine_id,
        "source_tree": tree,
        "outputs_sha256": _outputs_sha256(outputs),
    }
    scratch = path.with_name(path.name + ".new")
    scratch.write_bytes(canonical_json_bytes(document))
    scratch.replace(path)
    return path


def remove_build_stamp(root: Path, engine_id: str) -> None:
    """A build that cannot be stamped leaves no older stamp that would vouch for it."""
    stamp_path(root, engine_id).unlink(missing_ok=True)


def require_current_stamp(root: Path, engine_id: str, tree: str, outputs: list[JsonObject]) -> None:
    """Refuse outputs that were not built from the current consumed-input tree."""
    path = stamp_path(root, engine_id)
    if not path.is_file():
        raise BenchmarkError(
            "BENCH_ENGINE_BUILD", f"{engine_id} has no build stamp; build the engine again"
        )
    stamp = load_json(path, "build stamp")
    if stamp.get("schema") != SCHEMA or stamp.get("engine_id") != engine_id:
        raise BenchmarkError("BENCH_ENGINE_BUILD", f"{engine_id} build stamp is not its own")
    if stamp.get("outputs_sha256") != _outputs_sha256(outputs):
        raise BenchmarkError(
            "BENCH_ENGINE_BUILD",
            f"{engine_id} outputs changed since they were stamped; build the engine again",
        )
    if require_string(stamp.get("source_tree"), "stamped source tree") != tree:
        raise BenchmarkError(
            "BENCH_ENGINE_BUILD",
            f"{engine_id} was built from another source tree than the current {tree[:12]}; "
            "build the engine again",
        )
