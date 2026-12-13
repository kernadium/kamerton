"""Rooted durable I/O behind FileStore, separate from queue command semantics."""

from __future__ import annotations

import fcntl
import os
import secrets
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager, suppress
from pathlib import Path, PurePosixPath

from ..checksum_files import ChecksumFileSpec, write_checksum_file_at
from ..jsonio import (
    MAXIMUM_JSON_BYTES,
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    descriptor_identity,
    document_json_bytes,
    exists_at,
    open_authenticated_directory,
    open_directory_at,
    open_parent_at,
    parse_json_bytes,
    read_regular_descriptor,
    regular_descriptor_identity,
    sha256_bytes,
    validate_relative_path,
    write_new_at,
)
from .completion_bytes import file_metadata, metadata_identity


@contextmanager
def owned_parent(root: Path, path: Path) -> Iterator[tuple[int, str]]:
    """Hold a nofollow parent handle for an existing path beneath the owned root."""
    # FileStore supplies an authenticated /proc/self/fd alias; do not resolve it
    # or engine-controlled descendants. Every component below this root is nofollow.
    descriptor = os.open(root, os.O_RDONLY | os.O_CLOEXEC | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        parent, leaf = open_parent_at(descriptor, anchored_relative(root, path), create=False)
    finally:
        os.close(descriptor)
    try:
        yield parent, leaf
    finally:
        os.close(parent)


def stream_file_record(bundle: Path, path: Path) -> JsonObject:
    """Fingerprint one owned regular inode without following any directory symlink."""
    try:
        with owned_parent(bundle, path) as (parent, leaf):
            descriptor = os.open(
                leaf, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent
            )
            try:
                before = file_metadata(descriptor)
                count, digest = descriptor_identity(descriptor)
                if (
                    file_metadata(descriptor) != before
                    or metadata_identity(os.stat(leaf, dir_fd=parent, follow_symlinks=False))
                    != before
                ):
                    raise BenchmarkError(
                        "BENCH_TRAIN_ARTIFACT", "state changed while fingerprinted"
                    )
                return {
                    "path": path.relative_to(bundle).as_posix(),
                    "byte_count": count,
                    "sha256": digest,
                }
            finally:
                os.close(descriptor)
    except OSError as error:
        raise BenchmarkError("BENCH_FILE_READ", "cannot fingerprint declared artifact") from error


def load_owned_json(root: Path, path: Path, description: str) -> JsonObject:
    """Read canonical bounded JSON through the same confined directory handles."""
    with owned_parent(root, path) as (parent, leaf):
        try:
            descriptor = os.open(
                leaf, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent
            )
        except OSError as error:
            raise BenchmarkError("BENCH_FILE_READ", "cannot read owned JSON") from error
        try:
            serialized = read_regular_descriptor(descriptor)
        finally:
            os.close(descriptor)
    document = parse_json_bytes(serialized, description)
    if canonical_json_bytes(document) != serialized:
        raise BenchmarkError("BENCH_JSON_CANONICAL", f"{description} is not canonical JSON")
    return document


def dispose_owned_files(root: Path, returns: dict[Path, Path], removals: list[Path]) -> None:
    """Admit every source/return parent before changing any owned transient path."""
    with ExitStack() as handles:
        sources = {
            path: handles.enter_context(owned_parent(root, path)) for path in [*returns, *removals]
        }
        destinations = {
            path: handles.enter_context(owned_parent(root, path)) for path in returns.values()
        }
        for parent, leaf in destinations.values():
            if exists_at(parent, leaf):
                raise BenchmarkError(
                    "BENCH_CREATE_ONCE", "initial-state return would replace bytes"
                )
        for source, target in returns.items():
            parent, leaf = sources[source]
            destination, name = destinations[target]
            os.rename(leaf, name, src_dir_fd=parent, dst_dir_fd=destination)
        for path in removals:
            parent, leaf = sources[path]
            os.unlink(leaf, dir_fd=parent)


def open_stored_directory(directory: Path, *, create: bool = True) -> int:
    """Open a directory without O_NOFOLLOW failing on a /proc/self/fd/<fd> alias."""
    fd_prefix = ("/", "proc", "self", "fd")
    prefix_length = len(fd_prefix)
    if directory.parts[:prefix_length] == fd_prefix and len(directory.parts) > prefix_length:
        try:
            root_fd = int(directory.parts[prefix_length])
            return open_directory_at(root_fd, directory.parts[prefix_length + 1 :], create=create)
        except (OSError, ValueError) as caught_error:
            raise BenchmarkError("BENCH_STATE_ROOT", "authentication failed") from caught_error
    return open_authenticated_directory(directory.absolute(), create=create)


class OwnedFileWriter:
    """Create-once file operations on FileStore's already authenticated directory."""

    root: Path
    _root_fd: int

    def create_once_json(self, path: Path, document: JsonValue, *, document_kind: str = "") -> None:
        self.create_once_bytes(
            path, document_json_bytes(document, document_kind=document_kind, description=str(path))
        )

    def publish_once_json(
        self, path: Path, document: JsonValue, *, document_kind: str = ""
    ) -> None:
        """Atomically publish canonical JSON once, reusing identical single-link bytes on replay."""
        expected = document_json_bytes(document, document_kind=document_kind, description=str(path))
        parent, leaf = open_parent_at(
            self._root_fd, anchored_relative(self.root, path), create=True
        )
        try:
            write_checksum_file_at(
                parent,
                leaf,
                expected,
                ChecksumFileSpec(MAXIMUM_JSON_BYTES, "BENCH_FILE_CREATE", f"state file {leaf}"),
                create_error_code="BENCH_FILE_CREATE",
            )
        finally:
            os.close(parent)

    def create_once_bytes(self, path: Path, serialized: bytes) -> None:
        """Durably create bytes within this store without exposing its root descriptor."""
        write_owned_bytes(self._root_fd, self.root, path, serialized)

    def create_once_descriptor(self, path: Path, source: int, expected: tuple[int, str]) -> None:
        """Stream an authenticated source into one create-once owned file."""
        copy_owned_descriptor(self._root_fd, self.root, path, source, expected)


def directory_identity(declared: Path, descriptor: int) -> str:
    """Bind the declared directory spelling and the authenticated inode, without reopening."""
    metadata = os.fstat(descriptor)
    return "state-" + sha256_bytes(
        canonical_json_bytes(
            {
                "canonical_path": os.fspath(declared),
                "device": metadata.st_dev,
                "inode": metadata.st_ino,
            }
        )
    )


@contextmanager
def locked_file(root_fd: int, relative: str) -> Iterator[None]:
    parts = relative_parts(Path(relative))
    parent, leaf = open_parent_at(root_fd, parts, create=True)
    try:
        descriptor = os.open(
            leaf,
            os.O_RDWR | os.O_CREAT | os.O_CLOEXEC | os.O_NOFOLLOW,
            0o600,
            dir_fd=parent,
        )
    except OSError as caught_error:
        os.close(parent)
        raise BenchmarkError("BENCH_LOCK", "cannot open state lock") from caught_error
    os.close(parent)
    with os.fdopen(descriptor, "r+b", closefd=True) as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        yield


def replace_at(directory_fd: int, leaf: str, serialized: bytes, *, stem: str) -> None:
    """Durably stage bytes as .<stem>.<random>.tmp, then rename them over leaf in one step."""
    temporary = f".{stem}.{secrets.token_hex(12)}.tmp"
    write_new_at(directory_fd, temporary, serialized)
    try:
        os.rename(temporary, leaf, src_dir_fd=directory_fd, dst_dir_fd=directory_fd)
        os.fsync(directory_fd)
    finally:
        with suppress(FileNotFoundError):
            os.unlink(temporary, dir_fd=directory_fd)


def replace_queue(root_fd: int, state: JsonObject) -> None:
    replace_at(root_fd, "queue-state.json", document_json_bytes(state), stem="queue-state")


def write_owned_bytes(root_fd: int, root: Path, path: Path, serialized: bytes) -> None:
    """Keep rooted durable file I/O behind FileStore's public byte-creation method."""
    relative = anchored_relative(root, path)
    parent, leaf = open_parent_at(root_fd, relative, create=True)
    try:
        write_new_at(parent, leaf, serialized)
    finally:
        os.close(parent)


def relative_parts(relative: Path) -> tuple[str, ...]:
    return PurePosixPath(validate_relative_path(relative.as_posix(), "state path")).parts


def copy_owned_descriptor(
    root_fd: int, root: Path, path: Path, source: int, expected: tuple[int, str]
) -> None:
    """Create a private independent copy without buffering a binary or replacing a file."""
    if regular_descriptor_identity(source) != expected:
        raise BenchmarkError("BENCH_OUTPUT_STAGING", "registered output identity differs")
    parent, leaf = open_parent_at(root_fd, anchored_relative(root, path), create=True)
    try:
        destination = os.open(
            leaf,
            os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC | os.O_NOFOLLOW,
            os.fstat(source).st_mode & 0o777,
            dir_fd=parent,
        )
        try:
            while chunk := os.read(source, 1 << 20):
                view = memoryview(chunk)
                while view:
                    written = os.write(destination, view)
                    if written == 0:
                        raise BenchmarkError("BENCH_OUTPUT_STAGING", "copy made no progress")
                    view = view[written:]
            if (
                descriptor_identity(destination) != expected
                or regular_descriptor_identity(source) != expected
            ):
                raise BenchmarkError("BENCH_OUTPUT_STAGING", "registered or staged output changed")
            os.fsync(destination)
            os.fsync(parent)
        finally:
            os.close(destination)
    finally:
        os.close(parent)


def anchored_relative(root: Path, path: Path) -> tuple[str, ...]:
    try:
        relative = path.relative_to(root)
    except ValueError as caught_error:
        raise BenchmarkError(
            "BENCH_PATH", "state path is outside authenticated root"
        ) from caught_error
    return relative_parts(relative)
