"""Single-fault controls for retained graph and optimizer fixture declarations."""

import hashlib
import json
import re
from typing import Any, cast

import pytest
import rfc8785
from pytest import MonkeyPatch

from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.runner.protocol.protocol_records import decode_selftest_fixture_manifest
from tests.selftest.selftest_generation_test_support import generate_selftest_for_test

type DocumentPath = tuple[str | int, ...]

_GRAPH = ("route_templates", 0, "row", "comparison")
_ENTRY = (*_GRAPH, "comparisons", 0)
_VARIANT = ("route_templates", 2, "row", "comparison", "variants", 0)
_STEP = (*_VARIANT, "steps", 0)
_IDENTITY = (*_ENTRY, "expected_pack_identity")

_FAULTS: tuple[tuple[DocumentPath, object, str], ...] = (
    (("route_templates",), [], "selftest route templates must be a nonempty array"),
    (
        ("route_templates", 0, "numeric_mode"),
        "fp16",
        "selftest route templates must be the ordered two-by-two inventory",
    ),
    (
        ("route_templates", 0, "row", "purpose"),
        "bad",
        "selftest route row identity or input is invalid",
    ),
    (
        ("route_templates", 0, "row", "contract_id"),
        "bad",
        "selftest route row identity or input is invalid",
    ),
    (
        ("route_templates", 0, "row", "input_sha256"),
        [],
        "selftest route row identity or input is invalid",
    ),
    (
        ("route_templates", 0, "row", "input_sha256"),
        "0" * 64,
        "selftest route row identity or input is invalid",
    ),
    ((*_GRAPH, "kind"), "exact_bytes", "selftest route comparison must be numerical"),
    ((*_GRAPH, "comparisons"), [], "selftest comparisons must be a nonempty array"),
    ((*_ENTRY, "comparison_id"), 1, "selftest comparison_id must be a nonempty string"),
    ((*_ENTRY, "comparison_id"), "", "selftest comparison_id must be a nonempty string"),
    ((*_ENTRY, "phase"), "forward", "selftest graph comparison phase is unsupported"),
    (
        (*_ENTRY, "tolerance_decision", "decision_id"),
        "TOL-002",
        "selftest comparison must use TOL-001",
    ),
    (
        (*_ENTRY, "tolerance_decision", "sha256"),
        "0" * 64,
        "selftest tolerance decision fields are incomplete or unknown",
    ),
    (
        (*_ENTRY, "tolerance_decision"),
        "bad",
        "selftest tolerance decision fields are incomplete or unknown",
    ),
    ((*_IDENTITY, "contract_id"), "bad", "selftest comparison identity fields are invalid"),
    (
        (*_IDENTITY, "media_type"),
        "application/json",
        "selftest comparison identity fields are invalid",
    ),
    (
        (*_STEP, "asset_version"),
        "graph",
        "selftest optimizer asset version or update count is invalid",
    ),
    (
        (*_STEP, "exact_update_count"),
        "0",
        "selftest optimizer asset version or update count is invalid",
    ),
    (
        (*_STEP, "groups", 0, "group"),
        "unknown",
        "selftest optimizer groups are incomplete or unordered",
    ),
    (
        (*_VARIANT, "optimizer_variant"),
        "unknown",
        "selftest optimizer variants must retain AdamW32 then hybrid q8",
    ),
    (
        (*_VARIANT, "source_case_manifest", "contract_id"),
        "kamerton:engine_protocol:1.0",
        "selftest optimizer variant must name a retained case manifest",
    ),
    (
        (*_VARIANT, "source_case_manifest", "sha256"),
        "0" * 64,
        "selftest optimizer variant must name a retained case manifest",
    ),
)


def _document(monkeypatch: MonkeyPatch) -> dict[str, Any]:
    material = generate_selftest_for_test(monkeypatch)
    return cast(
        dict[str, Any], json.loads(material.bundle.snapshot()[material.manifest_reference.path])
    )


def _refuse(document: dict[str, Any], message: str) -> None:
    payload = rfc8785.dumps(document)
    with pytest.raises(CanonicalReferenceError, match=f"^{re.escape(message)}$"):
        decode_selftest_fixture_manifest(
            payload,
            expected_byte_count=len(payload),
            expected_sha256=hashlib.sha256(payload).hexdigest(),
        )


class WhenSelftestRouteRecordsAreDecoded:
    def should_refuse_original_rows_when_the_claimed_judge_has_no_authority(
        self, monkeypatch: MonkeyPatch
    ) -> None:
        # Given: a correct original asset row under a syntactically valid third judge.
        document = _document(monkeypatch)
        document["route_templates"][0]["row"]["comparison"]["comparisons"][0][
            "tolerance_decision"
        ] = {"decision_id": "TOL-002"}
        # When: the format owner checks this independently authenticated record.
        # Then: an original-row identity cannot authorize an unrelated judging policy.
        _refuse(document, "selftest comparison must use TOL-001")

    def should_refuse_static_generation_decision_bindings(self, monkeypatch: MonkeyPatch) -> None:
        # Given: a current inventory carrying static generation decision-bindings.
        document = _document(monkeypatch)
        document["generation_identity"]["decision_bindings"] = [
            {"decision_id": "TOL-001", "sha256": "0" * 64}
        ]
        # When: the current format owner checks the full closed generation record.
        # Then: a static authority copy cannot re-enter the current runtime manifest.
        _refuse(document, "generation identity fields are incomplete or unknown")

    @pytest.mark.parametrize(
        ("path", "replacement", "message"),
        _FAULTS,
        ids=(
            "templates-empty",
            "template-mode",
            "row-purpose",
            "row-contract",
            "row-input-type",
            "row-input-unretained",
            "comparison-kind",
            "comparisons-empty",
            "comparison-id-type",
            "comparison-id-empty",
            "comparison-phase",
            "tolerance-decision",
            "extra-tolerance-digest",
            "tolerance-decision-shape",
            "pack-contract",
            "pack-media",
            "optimizer-asset-version",
            "optimizer-update-count",
            "optimizer-group",
            "optimizer-variant",
            "variant-manifest-contract",
            "variant-manifest-digest",
        ),
    )
    def should_refuse_a_single_structural_or_identity_fault(
        self, monkeypatch: MonkeyPatch, path: DocumentPath, replacement: object, message: str
    ) -> None:
        # Given: complete retained route declarations with one independently selected defect
        document = _document(monkeypatch)
        owner: Any = document
        for key in path[:-1]:
            owner = owner[key]
        owner[path[-1]] = replacement

        # When: the changed document carries its own correct byte identity
        # Then: the precise owned refusal identifies the invalid declaration, not its digest
        _refuse(document, message)

    @pytest.mark.parametrize(
        "count",
        [1, "", "\u0661", "x", "0", "01", "1" * 21, "18446744073709551616"],
        ids=(
            "integer",
            "empty",
            "non-ascii",
            "nondigit",
            "zero",
            "leading-zero",
            "too-long",
            "overflow",
        ),
    )
    def should_require_canonical_positive_uint64_content_sizes(
        self, monkeypatch: MonkeyPatch, count: object
    ) -> None:
        # Given: a graph expected-pack identity with one invalid byte-count spelling or range
        document = _document(monkeypatch)
        entry = document["route_templates"][0]["row"]["comparison"]["comparisons"][0]
        entry["expected_pack_identity"]["byte_count"] = count

        # When: the reader validates the authenticated comparison declaration
        # Then: bool/numeric coercion, leading zeros and uint64 overflow cannot hide in identities
        _refuse(document, "selftest comparison identity fields are invalid")

    @pytest.mark.parametrize(
        "fault",
        ["duplicate", "missing-field", "unknown-field", "nonobject", "steps"],
        ids=("duplicate", "missing-field", "unknown-field", "nonobject", "steps"),
    )
    def should_refuse_duplicate_sites_open_entries_and_incomplete_apply_sequences(
        self, monkeypatch: MonkeyPatch, fault: str
    ) -> None:
        # Given: a valid inventory and a single route-declaration shape defect
        document = _document(monkeypatch)
        entries = document["route_templates"][0]["row"]["comparison"]["comparisons"]
        message = "selftest comparison fields are incomplete or unknown"
        if fault == "duplicate":
            entries.append(entries[0])
            message = "selftest comparisons must not repeat a site"
        elif fault == "missing-field":
            del entries[0]["phase"]
        elif fault == "unknown-field":
            entries[0]["rule_id"] = "invented"
        elif fault == "nonobject":
            entries[0] = []
        else:
            document["route_templates"][2]["row"]["comparison"]["variants"][0]["steps"].pop()
            message = "selftest optimizer steps must be the ordered four applies"

        # When: decoding reaches the malformed comparison or ordered apply inventory
        # Then: only the exact approved closed representation is accepted
        _refuse(document, message)
