"""Read exact frozen operands; never regenerate a mutation or fit a candidate's bound."""

import hashlib
import json
import math
import os
import re
import stat
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, cast

from kamerton_canonical.diagnostics.gradient_row_tolerance import GradientRowAllowance
from kamerton_canonical.diagnostics.tolerance_calibration_records import _canonical_reference
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.tensorpack import TensorDType, TensorRecord

_ROOT = Path(__file__).resolve().parents[3]
_PATH = _ROOT / "canonical-reference/tests/fixtures/tolerance/gradient-row-faults.json"
_OBJECTS_DIR = _ROOT / "canonical-reference/tests/fixtures/tolerance/gradient-row-faults-objects"
_SHA256 = "dffb42ddeb34471eb52ed018d039b914ee473be2bfe4761d530fb02829c5eb52"
_CASE_COUNT = 26
_REJECT_COUNT = 24
_OBJECT_COUNT = 121
_SHA256_PATTERN = re.compile(r"[0-9a-f]{64}\Z", re.ASCII)
_KNOWN = frozenset(
    {
        ("1a", "phase01", "blocks.00000001.down_projection.weight"),
        ("1a", "phase01", "blocks.00000001.gate_projection.weight"),
    }
)


@dataclass(frozen=True, slots=True, kw_only=True)
class FrozenGradientRowFixture:
    """One fixed control context, independent of the current SCEN definition."""

    identity: tuple[str, str, str]
    expected: str
    origin: str
    canonical: TensorRecord
    center: TensorRecord
    candidate: TensorRecord
    profiles: tuple[TensorRecord, ...]
    positives: tuple[tuple[str, TensorRecord], ...]
    allowances: tuple[GradientRowAllowance, ...]

    @property
    def fixture_id(self) -> str:
        return "/".join(self.identity)


def _read_regular_file(path: Path) -> bytes:
    flags = os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW
    try:
        descriptor = os.open(path, flags)
    except OSError as error:
        raise CanonicalReferenceError(f"cannot open frozen fixture file {path.name}") from error
    try:
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode):
            raise CanonicalReferenceError(f"frozen fixture file is not regular: {path.name}")
        with os.fdopen(descriptor, "rb") as stream:
            descriptor = -1
            return stream.read()
    finally:
        if descriptor >= 0:
            os.close(descriptor)


def _record_from_object(value: object, objects_dir: Path, referenced: set[str]) -> TensorRecord:
    reference = _canonical_reference(value)
    if not reference.shape:
        raise CanonicalReferenceError("frozen tensor record contract differs")
    payload = _read_regular_file(objects_dir / f"{reference.payload_sha256}.bin")
    if hashlib.sha256(payload).hexdigest() != reference.payload_sha256:
        raise CanonicalReferenceError(
            f"frozen tensor payload checksum mismatch for {reference.payload_sha256}"
        )
    expected_bytes = math.prod(reference.shape) * (4 if reference.dtype is TensorDType.FP32 else 2)
    if not payload or len(payload) != expected_bytes:
        raise CanonicalReferenceError(
            f"frozen tensor payload extent differs for {reference.payload_sha256}"
        )
    referenced.add(reference.payload_sha256)
    return TensorRecord(
        name=reference.name,
        dtype=reference.dtype,
        shape=reference.shape,
        payload=payload,
    )


def _verify_object_directory_closure(objects_dir: Path, referenced: set[str]) -> None:
    if objects_dir.is_symlink() or not objects_dir.is_dir():
        raise CanonicalReferenceError("frozen tensor object directory is missing or invalid")
    present: set[str] = set()
    for entry in sorted(objects_dir.iterdir()):
        if entry.is_symlink() or not entry.is_file():
            raise CanonicalReferenceError(f"non-regular entry in fixture objects: {entry.name}")
        if not entry.name.endswith(".bin"):
            raise CanonicalReferenceError(f"unexpected fixture object filename: {entry.name}")
        digest = entry.name.removesuffix(".bin")
        if _SHA256_PATTERN.fullmatch(digest) is None:
            raise CanonicalReferenceError(f"invalid fixture object digest filename: {entry.name}")
        present.add(digest)
    if present != referenced or len(present) != _OBJECT_COUNT:
        raise CanonicalReferenceError("frozen tensor object directory closure differs")


def _load_corpus(
    manifest_path: Path, objects_dir: Path, expected_sha256: str
) -> tuple[FrozenGradientRowFixture, ...]:
    payload = _read_regular_file(manifest_path)
    if hashlib.sha256(payload).hexdigest() != expected_sha256:
        raise CanonicalReferenceError("frozen gradient-row fixture manifest digest differs")
    document = cast(dict[str, Any], json.loads(payload))
    referenced: set[str] = set()
    result = [_fixture(row, objects_dir, referenced) for row in document["rows"]]
    _verify_object_directory_closure(objects_dir, referenced)
    if (
        len(result) != _CASE_COUNT
        or sum(row.expected == "reject" for row in result) != _REJECT_COUNT
        or {row.identity for row in result if row.expected == "known_failure"} != _KNOWN
    ):
        raise CanonicalReferenceError("frozen gradient-row fixture corpus counts differ")
    return tuple(result)


@lru_cache(maxsize=1)
def frozen_row_fixtures() -> tuple[FrozenGradientRowFixture, ...]:
    """Authenticate the complete frozen corpus before exposing any parameterized case."""
    return _load_corpus(_PATH, _OBJECTS_DIR, _SHA256)


def _fixture(
    row: dict[str, Any], objects_dir: Path, referenced: set[str]
) -> FrozenGradientRowFixture:
    return FrozenGradientRowFixture(
        identity=(row["case"], row["phase"], row["stored_name"]),
        expected=row["expected"],
        origin=row["origin"]["kind"],
        canonical=_record_from_object(row["canonical"], objects_dir, referenced),
        center=_record_from_object(row["center"], objects_dir, referenced),
        candidate=_record_from_object(row["candidate"], objects_dir, referenced),
        profiles=tuple(
            _record_from_object(row["profiles"][name], objects_dir, referenced)
            for name in ("A", "P", "F")
        ),
        positives=tuple(
            (item["label"], _record_from_object(item["record"], objects_dir, referenced))
            for item in row["positives"]
        ),
        allowances=tuple(
            GradientRowAllowance(
                row_index=bound["row_index"],
                element_count=bound["element_count"],
                reference_rms=float(bound["reference_rms"]),
                maximum_profile_rms_error=float(bound["maximum_profile_rms_error"]),
                storage_floor=float(bound["storage_floor"]),
                limit=float(bound["limit"]),
            )
            for bound in row["row_bounds"]
        ),
    )
