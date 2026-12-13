"""Workload-scoped fill markers stored beside backend caches in a tuning store.

Each marker records the exact route, declared tuning roots, workload identity, and host-observable
XLA context under ``<tuning_store>/filled-workloads/<route_id>/<digest>.json`` without creating
files inside any engine's declared choice root.
"""

from __future__ import annotations

import importlib
import os
import re
import secrets
import stat
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, cast

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    load_json,
    require_array,
    require_object,
    require_string,
    sha256_bytes,
)
from ..publication.same_computation import STORE_VARIABLE, tuning_store
from .summary import fsync_directory

if TYPE_CHECKING:
    from ..forward_session.workload_profile import WorkloadProfile

_REACTANT_TUNING_ROOT = "reactant-autotune"
_FILLED_WORKLOADS_DIR = "filled-workloads"
_FILLED_WORKLOAD_SCHEMA = "kamerton.tuning-filled-workload/v1"
_ROUTE_ID_PATTERN = re.compile(r"[a-z0-9][a-z0-9_-]*\Z", flags=re.ASCII)


@dataclass(frozen=True, slots=True)
class WorkloadFillScope:
    """Route and workload identity for one populated tuning-store fill."""

    route_id: str
    workload_key: str


def route_workload_key(root: Path, template_path: Path, workload_profile: Path | None) -> str:
    """Return a canonical digest identifying the route template and selected workload."""
    template = load_json(root / template_path, "forward session route template")
    execution = require_object(template["requested_execution"], "requested_execution")
    if workload_profile is not None:
        loader = importlib.import_module("..forward_session.workload_profile", __package__)
        profile = cast("WorkloadProfile", loader.load_workload_profile(root, workload_profile))
        payload: JsonObject = {
            "kind": "workload_profile",
            "diagnostic_id": profile.diagnostic_id,
            "profile_sha256": profile.sha256,
            "requested_execution": execution,
        }
    else:
        workload_case = require_object(template["workload_case"], "workload_case")
        payload = {
            "kind": "template_workload_case",
            "workload_case": workload_case,
            "requested_execution": execution,
        }
    return sha256_bytes(canonical_json_bytes(payload))


def training_workload_key(plan_document: JsonObject) -> str:
    """Return a canonical digest identifying one training plan's route and materialized workload."""
    cells = require_array(plan_document.get("cells"), "cells")
    if len(cells) != 1:
        raise BenchmarkError("BENCH_TUNING_CHOICES_ENTRY", "training plan must contain one cell")
    cell = require_object(cells[0], "training cell")
    execution = require_object(cell.get("requested_execution"), "requested_execution")
    profile = require_object(cell.get("training_profile"), "training_profile")
    payload: JsonObject = {
        "kind": "training_workload",
        "point_id": require_string(cell.get("profile_id"), "profile_id"),
        "workload_sha256": require_string(profile.get("sha256"), "training_profile.sha256"),
        "requested_execution": execution,
    }
    return sha256_bytes(canonical_json_bytes(payload))


def _filled_marker_document(
    roots: Sequence[str], *, xla: bool, scope: WorkloadFillScope
) -> JsonObject:
    if _ROUTE_ID_PATTERN.fullmatch(scope.route_id) is None:
        raise BenchmarkError(
            "BENCH_TUNING_CHOICES_ENTRY", f"invalid tuning route identifier {scope.route_id!r}"
        )
    if not scope.workload_key:
        raise BenchmarkError("BENCH_TUNING_CHOICES_ENTRY", "tuning workload key must be nonempty")
    uname = os.uname()
    uses_reactant = _REACTANT_TUNING_ROOT in roots
    return {
        "schema": _FILLED_WORKLOAD_SCHEMA,
        "route_id": scope.route_id,
        "tuning_roots": list(roots),
        "workload_key": scope.workload_key,
        "xla_flags": os.environ.get("XLA_FLAGS", "") if xla else None,
        "kernel_release": uname.release if uses_reactant else None,
        "kernel_version": uname.version if uses_reactant else None,
    }


def _filled_marker_path(store: Path, document: JsonObject) -> Path:
    route_id = require_string(document["route_id"], "route_id")
    digest = sha256_bytes(canonical_json_bytes(document))
    return store / _FILLED_WORKLOADS_DIR / route_id / f"{digest}.json"


def _lstat_mode(path: Path, description: str) -> int | None:
    try:
        metadata = os.lstat(path)
    except FileNotFoundError:
        return None
    except OSError as error:
        raise BenchmarkError("BENCH_TUNING_CHOICES_ENTRY", f"{description} unreadable") from error
    if stat.S_ISLNK(metadata.st_mode):
        raise BenchmarkError("BENCH_TUNING_CHOICES_ENTRY", f"{description} is a symlink")
    return metadata.st_mode


def _require_real_directory(path: Path, description: str) -> bool:
    mode = _lstat_mode(path, description)
    if mode is None:
        return False
    if not stat.S_ISDIR(mode):
        raise BenchmarkError("BENCH_TUNING_CHOICES_ENTRY", f"{description} is not a directory")
    return True


def workload_marker_present(
    store: Path, roots: Sequence[str], *, xla: bool, scope: WorkloadFillScope
) -> bool:
    """Return True when a valid, canonical fill marker matches the route and workload scope."""
    document = _filled_marker_document(roots, xla=xla, scope=scope)
    marker_path = _filled_marker_path(store, document)
    marker_root = store / _FILLED_WORKLOADS_DIR
    if not _require_real_directory(marker_root, "filled tuning workloads directory"):
        return False
    if not _require_real_directory(marker_path.parent, f"filled tuning route {scope.route_id}"):
        return False
    mode = _lstat_mode(marker_path, f"filled tuning marker {marker_path.name}")
    if mode is None:
        return False
    if not stat.S_ISREG(mode):
        raise BenchmarkError(
            "BENCH_TUNING_CHOICES_ENTRY",
            f"filled tuning marker {marker_path.name} is not a regular file",
        )
    try:
        recorded = load_json(marker_path, "filled tuning workload marker", canonical=True)
    except (BenchmarkError, OSError) as error:
        raise BenchmarkError(
            "BENCH_TUNING_CHOICES_ENTRY",
            f"malformed filled tuning marker {marker_path.name}: {error}",
        ) from error
    if recorded != document:
        raise BenchmarkError(
            "BENCH_TUNING_CHOICES_ENTRY",
            f"filled tuning marker {marker_path.name} does not match its workload scope",
        )
    return True


def record_filled_workload(
    store: Path, roots: Sequence[str], *, xla: bool, scope: WorkloadFillScope
) -> Path:
    """Atomically persist one canonical workload fill marker outside all engine choice roots."""
    validated_store = tuning_store({STORE_VARIABLE: str(store)})
    document = _filled_marker_document(roots, xla=xla, scope=scope)
    payload = canonical_json_bytes(document)
    marker_path = _filled_marker_path(validated_store, document)
    marker_root = validated_store / _FILLED_WORKLOADS_DIR
    route_dir = marker_path.parent
    try:
        validated_store.mkdir(mode=0o700, parents=True, exist_ok=True)
        marker_root.mkdir(mode=0o700, exist_ok=True)
        route_dir.mkdir(mode=0o700, exist_ok=True)
    except OSError as error:
        raise BenchmarkError(
            "BENCH_TUNING_CHOICES_ROOT", "filled tuning workload directory not creatable"
        ) from error
    tuning_store({STORE_VARIABLE: str(validated_store)})
    _require_real_directory(marker_root, "filled tuning workloads directory")
    _require_real_directory(route_dir, f"filled tuning route {scope.route_id}")
    existing_mode = _lstat_mode(marker_path, f"filled tuning marker {marker_path.name}")
    if existing_mode is not None and not stat.S_ISREG(existing_mode):
        raise BenchmarkError(
            "BENCH_TUNING_CHOICES_ENTRY",
            f"filled tuning marker {marker_path.name} is not a regular file",
        )
    temporary = route_dir / f".{marker_path.name}.{secrets.token_hex(6)}.tmp"
    try:
        descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        try:
            handle = os.fdopen(descriptor, "wb")
        except BaseException:
            os.close(descriptor)
            raise
        with handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(marker_path)
        fsync_directory(route_dir)
    except OSError as error:
        temporary.unlink(missing_ok=True)
        raise BenchmarkError(
            "BENCH_TUNING_CHOICES_ENTRY",
            f"cannot persist filled tuning marker {marker_path.name}: {error}",
        ) from error
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return marker_path


__all__ = [
    "WorkloadFillScope",
    "record_filled_workload",
    "route_workload_key",
    "training_workload_key",
    "workload_marker_present",
]
