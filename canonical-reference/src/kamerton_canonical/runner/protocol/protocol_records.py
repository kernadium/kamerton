"""Backend-free closed protocol codecs for selection and declared selftest fixtures."""

import hashlib
import hmac
import json
import os
import stat
import sys
import tempfile
from collections.abc import Iterator, Mapping
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any, Final, Never, cast

import rfc8785

from ...configuration import ModelConfiguration, plan_parameter_shapes
from ...errors import ArtifactTransactionError, CanonicalReferenceError
from ...optimizer.cohorts import FreezeSelection, frozen_cohort_ordinals
from ...optimizer.ports import OptimizerError
from ..selftest.selftest_fixture_records import (
    expand_authenticated_selftest_inventory,
    selftest_manifest_document,
)
from .report_records import (
    ProtocolJsonObject,
    ProtocolJsonValue,
    ReportContractError,
    _is_protocol_json_value,
    _json_value,
    freeze_protocol_json_object,
)
from .request_records import SelectionJsonFormatError, decode_canonical_selection_json

_FREEZE_SELECTION_FIELDS: Final = frozenset({"frozen_cohort_ordinals"})
_LOWER_HEXADECIMAL_DIGITS: Final = frozenset("0123456789abcdef")
_SHA256_HEXADECIMAL_COUNT: Final = 64

__all__ = [
    "ArtifactTransactionError",
    "OrdinaryArtifactTransaction",
    "ProtocolJsonObject",
    "ResetSelectionFormatError",
    "ResetSelectionShapeError",
    "capture_engine_streams",
    "decode_freeze_selection_json",
    "decode_reset_selection",
    "decode_selftest_fixture_manifest",
    "encode_freeze_selection_json",
    "expand_authenticated_selftest_inventory",
    "freeze_selection_from_json",
    "freeze_selection_to_json",
    "protocol_json_value",
    "read_authenticated_file",
]


def protocol_json_value(value: ProtocolJsonValue) -> object:
    """Project validated immutable protocol JSON with the existing depth and cycle bounds."""
    if not _is_protocol_json_value(value):
        raise ReportContractError("protocol JSON projection requires a frozen JSON value")
    return _json_value(value)


def freeze_selection_to_json(
    graph_configuration: ModelConfiguration,
    freeze_selection: FreezeSelection,
) -> dict[str, object]:
    """Map one validated request-local selection to its closed JSON object."""

    frozen_cohort_ordinals(plan_parameter_shapes(graph_configuration), freeze_selection)
    return {"frozen_cohort_ordinals": list(freeze_selection.update_cohort_ordinals)}


def freeze_selection_from_json(
    graph_configuration: ModelConfiguration,
    value: object,
) -> FreezeSelection:
    """Map one closed JSON object to a graph-validated request-local selection."""

    if type(value) is not dict:
        raise OptimizerError("freeze_selection must be a JSON object")
    document = cast(dict[str, object], value)
    if frozenset(document) != _FREEZE_SELECTION_FIELDS:
        raise OptimizerError("freeze_selection fields are incomplete or unknown")
    ordinal_values = document["frozen_cohort_ordinals"]
    if type(ordinal_values) is not list or not all(
        type(ordinal_value) is str for ordinal_value in ordinal_values
    ):
        raise OptimizerError("frozen_cohort_ordinals must be a JSON string array")
    freeze_selection = FreezeSelection(
        update_cohort_ordinals=tuple(cast(list[str], ordinal_values))
    )
    frozen_cohort_ordinals(plan_parameter_shapes(graph_configuration), freeze_selection)
    return freeze_selection


def _canonical_json_bytes(value: object) -> bytes:
    try:
        return rfc8785.dumps(cast(Any, value))
    except rfc8785.CanonicalizationError as error:
        raise CanonicalReferenceError(
            "freeze selection cannot be represented as RFC 8785 JSON"
        ) from error


def encode_freeze_selection_json(
    graph_configuration: ModelConfiguration,
    freeze_selection: FreezeSelection,
) -> bytes:
    """Encode the closed freeze-selection leaf as RFC 8785 bytes without a newline."""

    return _canonical_json_bytes(freeze_selection_to_json(graph_configuration, freeze_selection))


def _object_without_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    document: dict[str, object] = {}
    for name, value in pairs:
        if name in document:
            raise OptimizerError(f"duplicate JSON field: {name}")
        document[name] = value
    return document


def _reject_nonfinite_number(value: str) -> Never:
    raise CanonicalReferenceError(f"non-finite JSON number: {value}")


def _require_external_identity(
    payload: bytes,
    expected_byte_count: int,
    expected_sha256: str,
    role: str = "freeze selection",
) -> None:
    valid_identity = (
        type(payload) is bytes
        and type(expected_byte_count) is int
        and expected_byte_count >= 0
        and type(expected_sha256) is str
        and len(expected_sha256) == _SHA256_HEXADECIMAL_COUNT
        and all(character in _LOWER_HEXADECIMAL_DIGITS for character in expected_sha256)
    )
    if not valid_identity:
        raise CanonicalReferenceError(
            f"{role} reader needs bytes, a nonnegative byte count, and lowercase SHA-256"
        )
    if len(payload) != expected_byte_count:
        raise CanonicalReferenceError(f"{role} byte count mismatch")
    if not hmac.compare_digest(hashlib.sha256(payload).hexdigest(), expected_sha256):
        raise CanonicalReferenceError(f"{role} SHA-256 mismatch")


def decode_freeze_selection_json(
    graph_configuration: ModelConfiguration,
    payload: bytes,
    *,
    expected_byte_count: int,
    expected_sha256: str,
) -> FreezeSelection:
    """Authenticate and strictly decode one closed canonical-JSON freeze leaf."""

    _require_external_identity(payload, expected_byte_count, expected_sha256)
    if payload.startswith(b"\xef\xbb\xbf"):
        raise CanonicalReferenceError("freeze selection JSON must not have a UTF-8 BOM")
    try:
        serialized = payload.decode("utf-8", errors="strict")
    except UnicodeDecodeError as error:
        raise CanonicalReferenceError("freeze selection JSON must be strict UTF-8") from error
    try:
        decoded = cast(
            object,
            json.loads(
                serialized,
                object_pairs_hook=_object_without_duplicate_keys,
                parse_constant=_reject_nonfinite_number,
            ),
        )
    except json.JSONDecodeError as error:
        raise CanonicalReferenceError("freeze selection payload must be valid JSON") from error
    if _canonical_json_bytes(decoded) != payload:
        raise CanonicalReferenceError("freeze selection bytes must be canonical RFC 8785 JSON")
    return freeze_selection_from_json(graph_configuration, decoded)


def decode_selftest_fixture_manifest(
    payload: bytes,
    *,
    expected_byte_count: int,
    expected_sha256: str,
) -> ProtocolJsonObject:
    """Authenticate shared fixture declarations; no execution, route admission or verdict."""

    _require_external_identity(payload, expected_byte_count, expected_sha256, "selftest manifest")
    try:
        document = selftest_manifest_document(json.loads(payload))
        if rfc8785.dumps(cast(Any, document)) != payload:
            raise CanonicalReferenceError("selftest fixture manifest must be exact canonical JSON")
        return freeze_protocol_json_object(document)
    except CanonicalReferenceError:
        raise
    except (ValueError, TypeError, KeyError, OverflowError, RecursionError) as error:
        raise CanonicalReferenceError(
            "selftest fixture manifest JSON or field values are invalid"
        ) from error


def _artifact_invalid(message: str) -> ArtifactTransactionError:
    return ArtifactTransactionError(message)


def _absolute(path: Path) -> Path:
    if "\x00" in str(path):
        raise _artifact_invalid("forward output path contains a null byte")
    # Normalize lexical parents without resolving symlinks before the pinned walk.
    return Path(os.path.normpath(path.absolute()))


def _open_directory(path: Path) -> int:
    """Walk pinned directory handles without following output-path symlinks."""

    root = os.open(path.anchor, os.O_RDONLY | os.O_DIRECTORY)
    try:
        return _open_descendant(root, path.parts[1:])
    finally:
        os.close(root)


def _open_descendant(root: int, parts: tuple[str, ...]) -> int:
    descriptor = os.dup(root)
    try:
        for part in parts:
            with suppress(FileExistsError):
                os.mkdir(part, dir_fd=descriptor)
            child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=descriptor)
            os.close(descriptor)
            descriptor = child
        return descriptor
    except BaseException:
        os.close(descriptor)
        raise


class OrdinaryArtifactTransaction:
    """Pin declared destinations under one request-owned output directory."""

    def __init__(self, directory: str, request_directory: Path, report_path: Path) -> None:
        if not directory:
            raise _artifact_invalid("forward requires an explicit output directory")
        self.root = _absolute(request_directory / directory)
        self.report = _absolute(report_path)
        self._require_inside(self.report)

    def _require_inside(self, path: Path) -> None:
        if path == self.root or not path.is_relative_to(self.root):
            raise _artifact_invalid("forward destination escapes the declared output directory")

    def destination(self, declaration: str, request_directory: Path) -> Path:
        if not declaration:
            raise _artifact_invalid("forward output requires a path")
        path = _absolute(request_directory / declaration)
        self._require_inside(path)
        if path == self.report:
            raise _artifact_invalid("forward artifact destination aliases its report")
        return path

    def publish(self, artifacts: Mapping[Path, bytes], report: bytes) -> None:
        """Verify all private siblings before linking artifacts, then commit report last."""

        candidates = (*artifacts.items(), (self.report, report))
        if len({path for path, _ in candidates}) != len(candidates):
            raise _artifact_invalid("forward publication has duplicate destinations")
        for path, payload in candidates:
            self._require_inside(path)
            if type(payload) is not bytes or not payload:
                raise ValueError("forward publication requires nonempty immutable payloads")
        parents: list[int] = []
        published: list[tuple[int, str, tuple[int, int]]] = []
        root = _open_directory(self.root)
        try:
            # Pin every parent and refuse collisions before creating any final destination.
            for path, _ in candidates:
                parent = _open_descendant(root, path.relative_to(self.root).parent.parts)
                parents.append(parent)
                try:
                    os.stat(path.name, dir_fd=parent, follow_symlinks=False)
                except FileNotFoundError:
                    continue
                raise FileExistsError(f"forward destination already exists: {path}")
            with tempfile.TemporaryDirectory(
                prefix=".forward-", dir=f"/proc/self/fd/{root}"
            ) as private:
                stages = self._stage(Path(private), candidates)
                for (path, _), parent, stage in zip(candidates, parents, stages, strict=True):
                    metadata = stage.stat()
                    os.link(stage, path.name, dst_dir_fd=parent, follow_symlinks=False)
                    published.append((parent, path.name, (metadata.st_dev, metadata.st_ino)))
                    os.fsync(parent)
        except BaseException:
            self._rollback(published)
            raise
        finally:
            for parent in parents:
                os.close(parent)
            os.close(root)

    @staticmethod
    def _rollback(published: list[tuple[int, str, tuple[int, int]]]) -> None:
        for parent, name, identity in reversed(published):
            with suppress(FileNotFoundError):
                observed = os.stat(name, dir_fd=parent, follow_symlinks=False)
                if (observed.st_dev, observed.st_ino) == identity:
                    os.unlink(name, dir_fd=parent)
                    os.fsync(parent)

    @staticmethod
    def _stage(directory: Path, candidates: tuple[tuple[Path, bytes], ...]) -> tuple[Path, ...]:
        staged: list[Path] = []
        for ordinal, (_, payload) in enumerate(candidates):
            path = directory / str(ordinal)
            with path.open("xb") as target:
                target.write(payload)
                target.flush()
                os.fsync(target.fileno())
            if hashlib.sha256(path.read_bytes()).digest() != hashlib.sha256(payload).digest():
                raise OSError("forward publication private stage did not verify")
            staged.append(path)
        return tuple(staged)


def read_authenticated_file(path: Path, byte_count: int, sha256: str) -> bytes:
    """Read the retained regular-file bounded mechanism; engines own declaration admission."""

    descriptor = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
    with os.fdopen(descriptor, "rb") as source:
        metadata = os.fstat(source.fileno())
        if not stat.S_ISREG(metadata.st_mode) or metadata.st_size != byte_count:
            raise OSError("input is not the declared regular file")
        payload = source.read(byte_count + 1)
    if len(payload) != byte_count or hashlib.sha256(payload).hexdigest() != sha256:
        raise OSError("input artifact length or digest mismatch")
    return payload


def _restore_streams(saved: tuple[int, int]) -> None:
    sys.stdout.flush()
    sys.stderr.flush()
    os.dup2(saved[0], 1)
    os.dup2(saved[1], 2)


@contextmanager
def capture_engine_streams() -> Iterator[None]:
    """Retain python_triton's process-stream isolation during a report-last artifact transaction."""
    sys.stdout.flush()
    sys.stderr.flush()
    saved = (os.dup(1), os.dup(2))
    try:
        with tempfile.TemporaryFile() as capture:
            os.dup2(capture.fileno(), 1)
            os.dup2(capture.fileno(), 2)
            try:
                yield
            except BaseException:
                _restore_streams(saved)
                capture.seek(0)
                sys.stderr.buffer.write(capture.read())
                sys.stderr.flush()
                raise
            _restore_streams(saved)
    finally:
        os.close(saved[0])
        os.close(saved[1])


class ResetSelectionFormatError(ValueError):
    """The supplied bytes are not strict canonical UTF-8 JSON."""


class ResetSelectionShapeError(ValueError):
    """The JSON object does not have the closed reset-selection representation."""


def decode_reset_selection(payload: bytes) -> tuple[tuple[str, str], ...]:
    """Return immutable raw coordinate strings from the retained closed representation."""
    try:
        document = decode_canonical_selection_json(payload)
    except SelectionJsonFormatError as error:
        raise ResetSelectionFormatError(str(error)) from error
    if type(document) is not dict or set(document) != {"selected_coordinates"}:
        raise ResetSelectionShapeError("reset selection fields differ from selected_coordinates")
    values = cast(dict[str, object], document)["selected_coordinates"]
    if type(values) is not list or not values:
        raise ResetSelectionShapeError("reset selection coordinates must be a nonempty array")
    coordinates: list[tuple[str, str]] = []
    for value in cast(list[object], values):
        if type(value) is not dict or set(value) != {"block_number", "intermediate_index"}:
            raise ResetSelectionShapeError("reset coordinate fields differ from the representation")
        members = cast(dict[str, object], value)
        block, index = members["block_number"], members["intermediate_index"]
        if type(block) is not str or type(index) is not str:
            raise ResetSelectionShapeError("reset coordinate values must be strings")
        coordinates.append((block, index))
    return tuple(coordinates)
