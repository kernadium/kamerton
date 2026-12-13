"""Source-owned current answer membership, separate from reusable wire codecs."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from typing import cast

from ...diagnostics.tolerance_calibration_store import _registry_document
from ..artifacts.content_store import BundleError, ContentObjectIdentity, object_path_for_sha256
from ..protocol.artifact_identity import (
    SuiteCaseReference,
    SuiteDiagnosticReference,
    closed_identity_document,
    decode_case_manifest,
    require_sha256,
)
from ..selftest.selftest_fixture_records import selftest_manifest_document
from ..suite.suite_records import decode_suite_manifest
from .placement import ANSWER_ROOTS

__all__ = ["current_answer_objects"]


def _answer_identity(root: str, reference: Mapping[str, object]) -> ContentObjectIdentity:
    digest = require_sha256(reference.get("sha256"), "answer object")
    relative = object_path_for_sha256(digest)
    if reference.get("path") not in (relative, root + "/" + relative):
        raise BundleError("answer reference differs from its exact CAS path")
    count = reference.get("byte_count")
    if type(count) not in (str, int):
        raise BundleError("answer reference has no canonical positive byte count")
    try:
        extent = int(cast(str | int, count))
    except ValueError as error:
        raise BundleError("answer reference has no canonical positive byte count") from error
    if extent <= 0 or str(extent) != str(count):
        raise BundleError("answer reference has no canonical positive byte count")
    return ContentObjectIdentity(root + "/" + relative, extent, digest)


def _suite_answer_objects(read: Callable[[str], bytes]) -> list[ContentObjectIdentity]:
    """Authenticate current suite/selftest roots and the complete typed case-member closure."""
    root = ANSWER_ROOTS[0]
    status = json.loads(read("spec/canonical-reference-status.json"))
    if type(status) is not dict:
        raise BundleError("current answer status is not an object")
    locator = closed_identity_document(
        status.get("suite_manifest"),
        frozenset({"path", "sha256", "byte_count"}),
        "answer suite locator",
    )
    suite_identity = _answer_identity(root, locator)
    inventory = selftest_manifest_document(
        json.loads(read("tests/conformance/selftest-fixtures/manifest.json"))
    )
    retained = cast(dict[str, object], inventory["retained_suite"])
    if _answer_identity(root, cast(Mapping[str, object], retained["manifest"])) != suite_identity:
        raise BundleError("source-owned suite and selftest answer locators disagree")
    suite = decode_suite_manifest(
        read(suite_identity.path),
        expected_byte_count=suite_identity.byte_count,
        expected_sha256=suite_identity.sha256,
    )
    identities = [suite_identity]
    identities.extend(
        _answer_identity(
            root,
            {
                "path": reference.path,
                "byte_count": reference.byte_count,
                "sha256": reference.sha256,
            },
        )
        for reference in suite.outputs
    )
    declared = {identity.path: identity for identity in identities}
    selections: tuple[SuiteCaseReference | SuiteDiagnosticReference, ...] = (
        *suite.cases,
        *suite.diagnostics,
    )
    for selection in selections:
        reference = selection.manifest
        identity = _answer_identity(
            root,
            {
                "path": reference.path,
                "byte_count": reference.byte_count,
                "sha256": reference.sha256,
            },
        )
        case = decode_case_manifest(
            read(identity.path),
            expected_byte_count=identity.byte_count,
            expected_sha256=identity.sha256,
        )
        if case.roster_id != selection.roster_id or (
            isinstance(selection, SuiteCaseReference)
            and case.numeric_mode != selection.numeric_mode
        ):
            raise BundleError("current case identity differs from its suite selection")
        for child in case.artifacts:
            identity = _answer_identity(
                root, {"path": child.path, "byte_count": child.byte_count, "sha256": child.sha256}
            )
            if declared.get(identity.path) != identity:
                raise BundleError("current suite output closure omits or contradicts a case member")
    return identities


def current_answer_objects(read: Callable[[str], bytes]) -> tuple[ContentObjectIdentity, ...]:
    """Select current data through source-owned declarations, never directory membership.

    The caller supplies its actual source/answer reader (for example immutable Git blobs
    for packaging). Undeclared control banks are not part of these contracts.
    This selects authenticated data inputs, not a conformance or qualification verdict.
    """
    identities = _suite_answer_objects(read)
    _, centers = _registry_document(read("spec/assets/tolerance/calibration.json"))
    for center in centers:
        if type(center) is not dict or set(center) != {"identity", "tensorpack", "record_count"}:
            raise BundleError("calibration center group fields differ")
        reference = center["tensorpack"]
        if type(reference) is not dict or set(reference) != {"path", "sha256", "byte_count"}:
            raise BundleError("calibration center reference fields differ")
        identities.append(_answer_identity(ANSWER_ROOTS[1], reference))
    selected: dict[str, ContentObjectIdentity] = {}
    for identity in identities:
        if identity.path in selected and selected[identity.path] != identity:
            raise BundleError("current answer declarations disagree on an object identity")
        selected[identity.path] = identity
    return tuple(selected[path] for path in sorted(selected))
