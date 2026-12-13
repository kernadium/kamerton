"""Per-machine tile choices for the dense tl.dot kernel: tuned once, then only read.

A process started with KAMERTON_TRITON_TILE_TUNING=1 lets Triton's autotuner time the kernel's
candidate tiles for each launch key it meets and saves the fastest. Every other process only reads
the saved choices; a key without one runs the kernel's documented default tile. Inside
force_default_tile() (used for capability probes), launches always run the documented default tile
without tuning or replaying saved choices. Every launch
reports its tile, the store file relative to the tuning store, that file's sha256 and whether the
tile was tuned or the default, so a verifier can compare runs against the declared store.

The project's tuning store is KAMERTON_TUNING_STORE, which the harness sets identically for
checked and timed runs; standalone use defaults to ${XDG_CACHE_HOME:-~/.cache}/kamerton, outside
the repository. Tile choices live in its triton-tile-choices directory, one file per machine
identity: the device's name, architecture and UUID, the HIP runtime and kernel release, the Triton
version, the kernel's source key and the candidate list, so a choice is never replayed on another
device, driver, compiler or kernel.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import tempfile
import threading
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Final, Literal

from kamerton_triton.data_type import TensorView

from . import torch_backend

TUNING_SETTING: Final = "KAMERTON_TRITON_TILE_TUNING"
TUNING_STORE_SETTING: Final = "KAMERTON_TUNING_STORE"
EVIDENCE_PATH_SETTING: Final = "KAMERTON_TRITON_TILE_CHOICE_EVIDENCE_PATH"
_DIRECTORY: Final = "triton-tile-choices"
_SCHEMA: Final = "kamerton.triton-tile-choices/v1"
_EVIDENCE_SCHEMA: Final = "kamerton.triton-tile-choice-session-diagnostic/v1"
_EVIDENCE_SCOPE: Final = "session_diagnostic"
_KERNEL_RELEASE: Final = platform.release()

type TileChoiceSource = Literal["tuned", "default"]


class TileChoiceError(RuntimeError):
    """The store or one of its saved choices is malformed, foreign or not a kernel candidate."""


@dataclass(frozen=True, slots=True)
class TileChoiceEvidence:
    """Route evidence for one product launch: its tile and where the tile came from."""

    launch_key: str
    tile: Mapping[str, int]
    choice_source: TileChoiceSource
    # The store file relative to the tuning store, and the sha256 of the bytes this process read
    # or last wrote; None while no file exists.
    store_path: str
    store_sha256: str | None


@dataclass(frozen=True, slots=True)
class KernelTuningIdentity:
    """What a saved tile depends on besides the device: compiler, kernel source, candidates."""

    triton_version: str
    kernel_source: str
    candidates: tuple[dict[str, int], ...]


class TileChoiceStore:
    """One machine identity's saved choices, read once and rewritten only while tuning."""

    def __init__(
        self,
        tuning_store: Path,
        identity: Mapping[str, object],
        candidates: Sequence[Mapping[str, int]],
        *,
        tuning: bool,
    ) -> None:
        self.tuning = tuning
        digest = hashlib.sha256(_canonical(identity)).hexdigest()
        self.relative_path = PurePosixPath(_DIRECTORY, f"{digest}.json")
        self.path = tuning_store / self.relative_path
        self._identity = dict(identity)
        self._candidates = tuple(dict(candidate) for candidate in candidates)
        self._choices, self._sha256 = self._read()
        self._lookup_cache: dict[tuple[str, int], tuple[dict[str, int], TileChoiceEvidence]] = {}

    def saved(self, launch_key: str) -> dict[str, int] | None:
        """Return the saved tile for one launch key, or None when nothing was saved for it."""

        choice = self._choices.get(launch_key)
        return None if choice is None else dict(choice)

    def resolve_replay(
        self, launch_key: str, default_tile: Mapping[str, int]
    ) -> tuple[dict[str, int], TileChoiceEvidence] | None:
        """Return cached (tile, evidence) when no autotune run is needed; None to autotune."""

        if default_tile_forced():
            chosen = dict(default_tile)
            return (chosen, TileChoiceEvidence(launch_key, chosen, "default", "", None))
        cache_key = (launch_key, id(default_tile))
        cached = self._lookup_cache.get(cache_key)
        if cached is not None:
            return cached
        choice = self._choices.get(launch_key)
        if choice is None and self.tuning:
            return None
        chosen = dict(default_tile) if choice is None else dict(choice)
        source: TileChoiceSource = "default" if choice is None else "tuned"
        resolved = (chosen, self.evidence(launch_key, chosen, source))
        self._lookup_cache[cache_key] = resolved
        return resolved

    def save(self, launch_key: str, tile: Mapping[str, int]) -> None:
        """Merge one tuned tile into the store file; only a tuning process writes."""

        if not self.tuning:
            raise TileChoiceError("only a tuning process may save tile choices")
        self._lookup_cache.clear()
        choices, _sha256 = self._read()
        choices[launch_key] = self._candidate(launch_key, tile)
        payload = _canonical({"choices": choices, "identity": self._identity, "schema": _SCHEMA})
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        descriptor, temporary = tempfile.mkstemp(dir=self.path.parent, prefix=".tile-choices-")
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
        Path(temporary).replace(self.path)
        self._choices, self._sha256 = choices, hashlib.sha256(payload).hexdigest()
        self._lookup_cache.clear()

    def evidence(
        self, launch_key: str, tile: Mapping[str, int], source: TileChoiceSource
    ) -> TileChoiceEvidence:
        """Record the launch's tile with the store state it was chosen from."""

        return TileChoiceEvidence(
            launch_key, dict(tile), source, str(self.relative_path), self._sha256
        )

    def _read(self) -> tuple[dict[str, dict[str, int]], str | None]:
        try:
            payload = self.path.read_bytes()
        except FileNotFoundError:
            return {}, None
        try:
            document = json.loads(payload)
        except json.JSONDecodeError as error:
            raise TileChoiceError(f"tile-choice store {self.path} is not JSON") from error
        if (
            type(document) is not dict
            or set(document) != {"choices", "identity", "schema"}
            or document["schema"] != _SCHEMA
            or document["identity"] != self._identity
            or type(document["choices"]) is not dict
        ):
            raise TileChoiceError(f"tile-choice store {self.path} is not this machine's store")
        choices = {
            str(launch_key): self._candidate(str(launch_key), tile)
            for launch_key, tile in document["choices"].items()
        }
        return choices, hashlib.sha256(payload).hexdigest()

    def _candidate(self, launch_key: str, tile: object) -> dict[str, int]:
        for candidate in self._candidates:
            if tile == candidate:
                return dict(candidate)
        raise TileChoiceError(f"saved tile for {launch_key} is not a kernel candidate: {tile}")


_STORES: dict[tuple[str, bytes, Path, bool], TileChoiceStore] = {}
_FAST_STORES: dict[
    tuple[str, str, str, str, str, str, int, Path, bool],
    tuple[tuple[str, bytes, Path, bool], TileChoiceStore],
] = {}
_EVIDENCE_LOCK: Final = threading.Lock()
_FORCE_DEFAULT_TILE: Final[ContextVar[bool]] = ContextVar(
    "kamerton_triton_force_default_tile", default=False
)


def default_tile_forced() -> bool:
    """Return True inside a fixed-default-tile scope such as capability probes."""

    return _FORCE_DEFAULT_TILE.get()


@contextmanager
def force_default_tile() -> Iterator[None]:
    """Run dense launches with DEFAULT_TILE only, never tuning or replaying saved choices."""

    token = _FORCE_DEFAULT_TILE.set(True)
    try:
        yield
    finally:
        _FORCE_DEFAULT_TILE.reset(token)


@dataclass(slots=True)
class _RecordedLaunchChoice:
    tile: dict[str, int]
    choice_sources: set[TileChoiceSource]
    store_path: str
    store_sha256: str | None
    launch_count: int = 0


_OBSERVED_LAUNCHES: dict[str, _RecordedLaunchChoice] = {}


def _session_diagnostic_enabled() -> bool:
    """Return True only when opt-in session diagnostic export is configured."""

    return bool(os.environ.get(EVIDENCE_PATH_SETTING))


def reset_observed_launch_choices() -> None:
    """Clear process-recorded session diagnostic tile choices before a runner invocation or test."""

    if not _session_diagnostic_enabled() and not _OBSERVED_LAUNCHES:
        return
    with _EVIDENCE_LOCK:
        _OBSERVED_LAUNCHES.clear()


def record_launch_evidence(evidence: TileChoiceEvidence) -> TileChoiceEvidence:
    """Record one launch key's session diagnostic choice only when opt-in export is configured.

    Ordinary library and engine callers with KAMERTON_TRITON_TILE_CHOICE_EVIDENCE_PATH unset
    perform no lock acquisition, dictionary copies, or process-wide key retention.
    """

    if not _session_diagnostic_enabled():
        return evidence
    with _EVIDENCE_LOCK:
        entry = _OBSERVED_LAUNCHES.get(evidence.launch_key)
        if entry is None:
            _OBSERVED_LAUNCHES[evidence.launch_key] = _RecordedLaunchChoice(
                tile=dict(evidence.tile),
                choice_sources={evidence.choice_source},
                store_path=evidence.store_path,
                store_sha256=evidence.store_sha256,
                launch_count=1,
            )
        else:
            entry.tile = dict(evidence.tile)
            entry.choice_sources.add(evidence.choice_source)
            entry.store_path = evidence.store_path
            entry.store_sha256 = evidence.store_sha256
            entry.launch_count += 1
    return evidence


def observed_launch_choices() -> dict[str, dict[str, object]]:
    """Return a deterministic sorted snapshot of observed per-launch-key session diagnostics."""

    with _EVIDENCE_LOCK:
        snapshot: dict[str, dict[str, object]] = {}
        for launch_key in sorted(_OBSERVED_LAUNCHES):
            entry = _OBSERVED_LAUNCHES[launch_key]
            # Fail closed across the session: if any launch for a key fell back to default,
            # report "default".
            source: TileChoiceSource = "default" if "default" in entry.choice_sources else "tuned"
            snapshot[launch_key] = {
                "choice_source": source,
                "launch_count": entry.launch_count,
                "launch_key": launch_key,
                "store_path": entry.store_path,
                "store_sha256": entry.store_sha256,
                "tile": dict(entry.tile),
            }
        return snapshot


def session_launch_choices() -> list[dict[str, object]]:
    """Return process-wide session diagnostic launch entries (not scored per-request receipts).

    This summary aggregates all launches since runner startup without request or sample identity
    and is intentionally distinct from route_runner/choice_source.py scored receipt evidence.
    """

    entries: list[dict[str, object]] = []
    for launch_key, row in observed_launch_choices().items():
        source = row["choice_source"]
        item: dict[str, object] = {
            "choice_source": source,
            "launch_key": launch_key,
        }
        if source == "tuned":
            item["store_path"] = row["store_path"]
        entries.append(item)
    return entries


def tile_choice_evidence_document() -> dict[str, object]:
    """Build the opt-in session-diagnostic sidecar record for observed dense launch keys."""

    launch_keys = observed_launch_choices()
    all_tuned = bool(launch_keys) and all(
        row["choice_source"] == "tuned" for row in launch_keys.values()
    )
    return {
        "all_tuned": all_tuned,
        "launch_keys": launch_keys,
        "schema": _EVIDENCE_SCHEMA,
        "scope": _EVIDENCE_SCOPE,
        "session_launch_choices": session_launch_choices(),
        "tuning_enabled": _tuning_requested(),
    }


def export_observed_tile_choices_if_configured() -> Path | None:
    """Atomically write observed launch-key choice_source evidence when the env path is set."""

    declared = os.environ.get(EVIDENCE_PATH_SETTING, "")
    if not declared:
        return None
    destination = Path(declared)
    if not destination.is_absolute():
        raise TileChoiceError(f"{EVIDENCE_PATH_SETTING} must be an absolute path: {destination}")
    payload = _canonical(tile_choice_evidence_document())
    destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(dir=destination.parent, prefix=".tile-evidence-")
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
        Path(temporary).replace(destination)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise
    return destination


def machine_store(device_reference: TensorView, kernel: KernelTuningIdentity) -> TileChoiceStore:
    """Open, once per process, the store for this device, runtime, compiler and kernel."""

    tuning, tuning_store = _tuning_requested(), _tuning_store()
    device = torch_backend.runtime_device_identity(device_reference)
    if not _STORES:
        _FAST_STORES.clear()
    fast_key = (
        device["uuid"],
        device["architecture"],
        device["name"],
        device["hip_runtime"],
        kernel.triton_version,
        kernel.kernel_source,
        id(kernel.candidates),
        tuning_store,
        tuning,
    )
    fast_hit = _FAST_STORES.get(fast_key)
    if fast_hit is not None and _STORES.get(fast_hit[0]) is fast_hit[1]:
        return fast_hit[1]
    identity = {
        "candidates": list(kernel.candidates),
        "device": {name: device[name] for name in ("architecture", "name", "uuid")},
        "driver": {"hip_runtime": device["hip_runtime"], "kernel_release": _KERNEL_RELEASE},
        "kernel_source": kernel.kernel_source,
        "triton": kernel.triton_version,
    }
    cache_key = (device["uuid"], _canonical(identity), tuning_store, tuning)
    store = _STORES.get(cache_key)
    if store is None:
        store = TileChoiceStore(tuning_store, identity, kernel.candidates, tuning=tuning)
        _STORES[cache_key] = store
    _FAST_STORES[fast_key] = (cache_key, store)
    return store


def _tuning_requested() -> bool:
    setting = os.environ.get(TUNING_SETTING, "")
    if setting not in {"", "1"}:
        raise TileChoiceError(f"{TUNING_SETTING} accepts only 1 (tune) or nothing (replay)")
    return setting == "1"


def _tuning_store() -> Path:
    declared = os.environ.get(TUNING_STORE_SETTING)
    if declared:
        root = Path(declared)
    else:
        root = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "kamerton"
    if not root.is_absolute():
        raise TileChoiceError(f"{TUNING_STORE_SETTING} must be an absolute path: {root}")
    return root


def _canonical(document: Mapping[str, object]) -> bytes:
    return json.dumps(document, sort_keys=True, separators=(",", ":")).encode()
