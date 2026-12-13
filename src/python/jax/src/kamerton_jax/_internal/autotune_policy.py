"""Host-only admission and trusted storage for ordinary GPU tuning choices."""

import hashlib
import json
import os
import secrets
import shlex
import stat
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from enum import Enum
from pathlib import Path
from typing import Protocol

CHOICE_CACHE = "xla_gpu_per_fusion_autotune_cache_dir"
_DISABLING = {
    "xla_gpu_autotune_level": frozenset(("0",)),
    "xla_gpu_deterministic_ops": frozenset(("true", "1")),
    "xla_gpu_exclude_nondeterministic_ops": frozenset(("true", "1")),
    "xla_gpu_experimental_enable_fusion_autotuner": frozenset(("false", "0")),
}
_OWNED_OPTIONS = frozenset(
    (
        CHOICE_CACHE,
        "xla_gpu_load_autotune_results_from",
        "xla_gpu_dump_autotune_results_to",
        "xla_gpu_require_complete_aot_autotune_results",
    )
)
_MODE_OPTION = "xla_gpu_experimental_autotune_cache_mode"
_COMPLETE_OPTION = "xla_gpu_require_complete_aot_autotune_results"
type _CompilerOption = str | bool | int | float


class _CompilePhase(Enum):
    TUNING = "tuning"
    CONFORMANCE = "conformance"
    TIMING = "timing"


_PHASE = ContextVar("jax_private_compile_phase", default=_CompilePhase.TUNING)


@contextmanager
def _phase_scope(phase: _CompilePhase) -> Iterator[None]:
    """Private invocation scope; no request, configuration or environment sets it."""
    if not isinstance(phase, _CompilePhase):
        raise ValueError("JAX private compilation requires an exact engine-owned phase")
    token = _PHASE.set(phase)
    try:
        yield
    finally:
        _PHASE.reset(token)


def _compiler_options(
    original: Mapping[str, _CompilerOption] | None = None,
) -> dict[str, _CompilerOption]:
    """Own only cache mode/completeness; preserve every numerical compile option."""
    options = dict(original or {})
    if set(options) & (_OWNED_OPTIONS | {_MODE_OPTION}):
        raise ValueError("JAX private phase owns cache mode, completeness and namespace options")
    replay = _PHASE.get() is not _CompilePhase.TUNING
    options.update({_MODE_OPTION: 2 if replay else 1, _COMPLETE_OPTION: replay})
    return options


class _Lowered[**Parameters, Result](Protocol):
    def compile(
        self, compiler_options: dict[str, _CompilerOption]
    ) -> Callable[Parameters, Result]: ...


def _compile_lowered[**Parameters, Result](
    lowered: _Lowered[Parameters, Result],
    original: Mapping[str, _CompilerOption] | None = None,
) -> Callable[Parameters, Result]:
    """Use the pinned per-compilation doorway; ordinary JIT callers are not wired here."""
    return lowered.compile(compiler_options=_compiler_options(original))


def require_tuning_on(environment: Mapping[str, str]) -> None:
    """Refuse verified disabling semantics without restricting unrelated XLA flags."""
    tokens = shlex.split(environment.get("XLA_FLAGS", ""))
    if tokens and not tokens[0].startswith("--"):
        raise ValueError("JAX tuning admission requires explicit, inspectable XLA_FLAGS options")
    for index, token in enumerate(tokens):
        if not token.startswith("--"):
            continue
        name, separator, value = token[2:].partition("=")
        if not separator:
            value = tokens[index + 1] if index + 1 < len(tokens) else "true"
            if value.startswith("--"):
                value = "true"
        if name.startswith("no") and (name[2:] in _DISABLING or name[2:] == _COMPLETE_OPTION):
            name, value = name[2:], "false"
        normalized = value.lower()
        if name == "xla_gpu_autotune_level":
            normalized = str(int(normalized))
        if name in _DISABLING and normalized in _DISABLING[name]:
            raise ValueError(f"JAX GPU autotuning cannot be disabled: {name}={value}")
        if name in _OWNED_OPTIONS or (name == _MODE_OPTION and normalized != "update"):
            raise ValueError(f"JAX tuning cache context owns compiler option {name}")


def context_bytes(context: Mapping[str, object]) -> bytes:
    """Serialize private context records deterministically, not as protocol evidence."""
    return json.dumps(context, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def file_digest(path: Path) -> str:
    """Hash actual regular bytes and refuse files that change while being read."""
    before = path.stat()
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    after = path.stat()
    identity = ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")
    if any(getattr(before, name) != getattr(after, name) for name in identity) or not stat.S_ISREG(
        before.st_mode
    ):
        raise OSError(f"tuning identity file changed or is not regular: {path}")
    return digest


def _require_trusted(path: Path, *, private_contents: bool = False) -> os.stat_result:
    facts = path.lstat()
    if (
        not (stat.S_ISDIR(facts.st_mode) or stat.S_ISREG(facts.st_mode))
        or facts.st_uid != os.geteuid()
        or (not private_contents and facts.st_mode & (stat.S_IWGRP | stat.S_IWOTH))
    ):
        raise OSError(f"JAX tuning cache is not trusted owner-only writable storage: {path}")
    return facts


def _is_transient_relative_path(relative: Path) -> bool:
    return any(
        part == "tmp" or part.startswith((".tmp_", ".tmp.")) or part.endswith(".tmp")
        for part in relative.parts
    )


def _raise_unless_vanished(error: OSError) -> None:
    if not isinstance(error, FileNotFoundError):
        raise error


def _trusted_entries(directory: Path, names: list[str]) -> Iterator[tuple[Path, os.stat_result]]:
    for name in sorted(names):
        entry = directory / name
        try:
            facts = _require_trusted(entry, private_contents=True)
        except FileNotFoundError:
            continue
        yield entry, facts


def _iter_trusted_entries(root: Path) -> Iterator[tuple[Path, os.stat_result]]:
    """Yield every enclosed inode below root after lstat validation, tolerating vanished entries."""
    for current, dirnames, filenames in os.walk(
        root, followlinks=False, onerror=_raise_unless_vanished
    ):
        current_path = Path(current)
        kept_dirs: list[str] = []
        for entry, facts in _trusted_entries(current_path, dirnames):
            kept_dirs.append(entry.name)
            yield entry, facts
        dirnames[:] = kept_dirs
        yield from _trusted_entries(current_path, filenames)


def _verify_existing_once(path: Path, payload: bytes) -> None:
    facts = _require_trusted(path)
    if not stat.S_ISREG(facts.st_mode):
        raise OSError(f"JAX tuning cache is not trusted owner-only writable storage: {path}")
    if path.read_bytes() != payload:
        raise OSError(f"JAX tuning cache context differs from its identity: {path}")


def _choice_entry_digest(path: Path) -> str:
    try:
        return file_digest(path)
    except FileNotFoundError:
        raise
    except OSError:
        facts = _require_trusted(path, private_contents=True)
        if not stat.S_ISREG(facts.st_mode):
            raise
        return file_digest(path)


def _require_private_root(path: Path) -> None:
    _require_trusted(path)
    if path.lstat().st_mode & (stat.S_IRWXG | stat.S_IRWXO):
        raise OSError(f"JAX tuning cache root must be private to its owner: {path}")


def trusted_directory(path: Path) -> None:
    """Reject symlink components before creating private directories below the cache root."""
    if not path.is_absolute():
        raise OSError("JAX tuning cache requires an absolute root")
    for component in reversed((path, *path.parents)):
        if component.is_symlink():
            raise OSError(f"JAX tuning cache path contains a symlink: {component}")
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    _require_trusted(path)


def write_once(path: Path, payload: bytes) -> None:
    """Atomically publish an immutable file once; refuse replacement or foreign bytes."""
    try:
        _verify_existing_once(path, payload)
    except FileNotFoundError:
        pass
    else:
        return
    stage = path.parent / f".tmp_{path.name}.{os.getpid()}.{secrets.token_hex(8)}"
    descriptor = os.open(stage, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(stage, path)
        except FileExistsError:
            _verify_existing_once(path, payload)
    finally:
        with suppress(FileNotFoundError):
            stage.unlink()


def select_namespace(root: Path, context: Mapping[str, object]) -> Path:
    """Select one authenticated namespace; retain old contexts and never clear caches."""
    trusted_directory(root.parent)
    trusted_directory(root)
    _require_private_root(root)
    payload = context_bytes(context)
    namespace = root / hashlib.sha256(payload).hexdigest()
    trusted_directory(namespace)
    _require_private_root(namespace)
    # XLA may use the caller's umask for entry files. Private root traversal
    # is the access boundary; every enclosed inode still requires this owner.
    for _entry, _facts in _iter_trusted_entries(namespace):
        pass
    write_once(namespace / "context.json", payload)
    trusted_directory(namespace / CHOICE_CACHE)
    return namespace


def choice_inventory(namespace: Path) -> dict[str, str]:
    """Inventory actual tuning entries only, never compiled-executable cache hits."""
    _require_private_root(namespace)
    choice_root = namespace / CHOICE_CACHE
    try:
        root_facts = _require_trusted(choice_root)
    except FileNotFoundError:
        return {}
    if not stat.S_ISDIR(root_facts.st_mode):
        raise OSError(f"JAX tuning cache is not trusted owner-only writable storage: {choice_root}")
    inventory: dict[str, str] = {}
    for path, facts in _iter_trusted_entries(choice_root):
        if not stat.S_ISREG(facts.st_mode) or _is_transient_relative_path(
            path.relative_to(choice_root)
        ):
            continue
        try:
            digest = _choice_entry_digest(path)
        except FileNotFoundError:
            continue
        inventory[str(path.relative_to(namespace))] = digest
    return inventory
