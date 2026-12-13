"""Closed backend-free representation of the shared selftest fixture inventory."""

import hashlib
from collections.abc import Mapping
from copy import deepcopy
from typing import Any, Final, cast

import rfc8785

from ...errors import CanonicalReferenceError
from ..protocol.artifact_identity import (
    artifact_reference_from_document,
    closed_identity_document,
    generation_identity_from_document,
    require_sha256,
)

_UINT64_DECIMAL_DIGITS: Final = 20
_MAXIMUM_UINT64: Final = 0xFFFF_FFFF_FFFF_FFFF


_SELFTEST_CONTRACT: Final = "kamerton:engine_protocol:1.0"
_COMMON_CONTRACTS: Final = {
    "dtype_scalar_conversion_kat": "kamerton:scalar_conversion_kat:1.0",
    "initialization_kat": "kamerton:initialization:1.0",
    "normal_random_numbers_kat": _SELFTEST_CONTRACT,
    "random_permutation_kat": _SELFTEST_CONTRACT,
}
_COMMON_ENCODINGS: Final = {
    "dtype_scalar_conversion_kat": "little_endian_words_utf8_route_order_retained_vector_order",
    "initialization_kat": "retained_parameter_tensorpack",
    "normal_random_numbers_kat": "binary32_little_endian_vector_order",
    "random_permutation_kat": "uint32_little_endian_vector_order",
}


def _selftest_array(value: object, role: str) -> list[object]:
    if type(value) is not list or not value:
        raise CanonicalReferenceError(f"{role} must be a nonempty array")
    return cast(list[object], value)


def _common_selftest_rows(value: object, artifact_digests: set[str]) -> None:
    names: list[str] = []
    for raw_row in _selftest_array(value, "selftest common rows"):
        row = closed_identity_document(
            raw_row,
            frozenset(
                {
                    "fixture_id",
                    "purpose",
                    "contract_id",
                    "input_sha256",
                    "comparison",
                }
            ),
            "selftest common row",
        )
        name = row["fixture_id"]
        if (
            type(name) is not str
            or name not in _COMMON_CONTRACTS
            or row["purpose"] != name
            or row["contract_id"] != _COMMON_CONTRACTS[name]
        ):
            raise CanonicalReferenceError("selftest common row identity is unsupported")
        names.append(name)
        comparison = closed_identity_document(
            row["comparison"],
            frozenset(
                {
                    "kind",
                    "expected_sha256",
                }
            ),
            "selftest common comparison",
        )
        if comparison["kind"] != "exact_bytes":
            raise CanonicalReferenceError("selftest common comparison must be exact_bytes")
        digests = (
            require_sha256(row["input_sha256"], "selftest input"),
            require_sha256(comparison["expected_sha256"], "selftest expected output"),
        )
        if not set(digests) <= artifact_digests:
            raise CanonicalReferenceError("selftest common row omits its retained input or answer")
    if names != sorted(_COMMON_CONTRACTS):
        raise CanonicalReferenceError("selftest common rows must be the ordered four-row inventory")


def _selftest_route_sources(value: object, artifact_digests: set[str]) -> None:
    pairs: list[tuple[object, object]] = []
    for raw_source in _selftest_array(value, "selftest route sources"):
        source = closed_identity_document(
            raw_source,
            frozenset(
                {
                    "roster_id",
                    "numeric_mode",
                    "manifest",
                }
            ),
            "selftest route source",
        )
        reference = artifact_reference_from_document(source["manifest"])
        if (
            reference.contract_id != "kamerton:case_manifest:1.0"
            or reference.sha256 not in artifact_digests
        ):
            raise CanonicalReferenceError(
                "selftest route source must name a retained case manifest"
            )
        pairs.append((source["roster_id"], source["numeric_mode"]))
    if pairs != [(roster, mode) for roster in ("1a", "2a", "2b", "3") for mode in ("bf16", "fp32")]:
        raise CanonicalReferenceError(
            "selftest route sources must retain both modes of 1a, 2a, 2b and 3"
        )


def selftest_manifest_document(value: object) -> dict[str, object]:
    """Validate the shared fixture representation without admitting an engine route."""
    document = _selftest_manifest_header(value)
    generation_identity_from_document(document["generation_identity"])
    return _selftest_manifest_contents(document)


def _selftest_manifest_header(value: object) -> dict[str, object]:
    document = closed_identity_document(
        value,
        frozenset(
            {
                "contract_id",
                "artifact_set_kind",
                "generation_identity",
                "common_rows",
                "common_output_encoding",
                "artifacts",
                "retained_suite",
                "route_sources",
                "route_templates",
            }
        ),
        "selftest fixture manifest",
    )
    if (
        document["contract_id"] != _SELFTEST_CONTRACT
        or document["artifact_set_kind"] != "selftest_fixture_inventory"
        or document["common_output_encoding"] != _COMMON_ENCODINGS
    ):
        raise CanonicalReferenceError(
            "selftest fixture manifest identity or output encoding is unsupported"
        )
    return document


def _selftest_manifest_contents(document: dict[str, object]) -> dict[str, object]:
    artifacts = tuple(
        artifact_reference_from_document(raw)
        for raw in _selftest_array(document["artifacts"], "selftest artifacts")
    )
    paths = tuple(artifact.path for artifact in artifacts)
    if paths != tuple(sorted(set(paths))) or any(
        artifact.path != f"objects/sha256/{artifact.sha256[:2]}/{artifact.sha256}"
        for artifact in artifacts
    ):
        raise CanonicalReferenceError(
            "selftest artifacts must be unique ordered content-addressed objects"
        )
    artifact_digests = {artifact.sha256 for artifact in artifacts}
    _common_selftest_rows(document["common_rows"], artifact_digests)
    _selftest_route_sources(document["route_sources"], artifact_digests)
    _selftest_route_templates(document["route_templates"], artifact_digests)
    retained = closed_identity_document(
        document["retained_suite"],
        frozenset(
            {
                "root",
                "manifest",
            }
        ),
        "selftest retained suite",
    )
    locator = closed_identity_document(
        retained["manifest"],
        frozenset(
            {
                "path",
                "byte_count",
                "sha256",
            }
        ),
        "selftest retained suite locator",
    )
    digest = require_sha256(locator["sha256"], "selftest retained suite")
    if (
        retained["root"] != "docs/evidence/goldens/v1"
        or locator["path"] != f"{retained['root']}/objects/sha256/{digest[:2]}/{digest}"
        or type(locator["byte_count"]) is not int
        or locator["byte_count"] <= 0
    ):
        raise CanonicalReferenceError("selftest retained suite locator is invalid")
    return document


def _selftest_content_identity(value: object, *, tensorpack: bool) -> None:
    fields = {"contract_id", "byte_count", "sha256"}
    if tensorpack:
        fields.add("media_type")
    identity = closed_identity_document(value, frozenset(fields), "selftest comparison identity")
    require_sha256(identity["sha256"], "selftest comparison identity")
    count = identity["byte_count"]
    contract = "kamerton:tensorpack:1.0" if tensorpack else "kamerton:tolerance:1.0"
    if (
        identity["contract_id"] != contract
        or type(count) is not str
        or not count.isascii()
        or not count.isdecimal()
        or count.startswith("0")
        or len(count) > _UINT64_DECIMAL_DIGITS
        or int(count) > _MAXIMUM_UINT64
        or (tensorpack and identity["media_type"] != "application/vnd.kamerton.tensorpack.v1")
    ):
        raise CanonicalReferenceError("selftest comparison identity fields are invalid")


def _selftest_comparisons(value: object, *, graph: bool) -> None:
    fields = {
        "comparison_id",
        "expected_pack_identity",
        "tolerance_asset_identity",
        "tolerance_decision",
    }
    if graph:
        fields.add("phase")
    sites: set[tuple[object, str]] = set()
    for raw in _selftest_array(value, "selftest comparisons"):
        entry = closed_identity_document(raw, frozenset(fields), "selftest comparison")
        if type(entry["comparison_id"]) is not str or not entry["comparison_id"]:
            raise CanonicalReferenceError("selftest comparison_id must be a nonempty string")
        if graph and entry["phase"] not in ("canonical_forward_v1", "canonical_backward_v1"):
            raise CanonicalReferenceError("selftest graph comparison phase is unsupported")
        site = (entry.get("phase"), entry["comparison_id"])
        if site in sites:
            raise CanonicalReferenceError("selftest comparisons must not repeat a site")
        sites.add(site)
        _selftest_content_identity(entry["expected_pack_identity"], tensorpack=True)
        _selftest_content_identity(entry["tolerance_asset_identity"], tensorpack=False)
        decision = closed_identity_document(
            entry["tolerance_decision"],
            frozenset({"decision_id"}),
            "selftest tolerance decision",
        )
        if decision["decision_id"] != "TOL-001":
            raise CanonicalReferenceError("selftest comparison must use TOL-001")


def _selftest_optimizer_steps(value: object) -> None:
    indices: list[object] = []
    for raw_step in _selftest_array(value, "selftest optimizer steps"):
        step = closed_identity_document(
            raw_step,
            frozenset(
                {
                    "apply_index",
                    "asset_version",
                    "groups",
                    "exact_update_count",
                    "expected_state",
                }
            ),
            "selftest optimizer step",
        )
        indices.append(step["apply_index"])
        if (
            step["asset_version"] != "tol001_optimizer_apply_asset_v1"
            or step["exact_update_count"] != step["apply_index"]
        ):
            raise CanonicalReferenceError(
                "selftest optimizer asset version or update count is invalid"
            )
        names: list[object] = []
        for raw_group in _selftest_array(step["groups"], "selftest optimizer groups"):
            group = closed_identity_document(
                raw_group, frozenset({"group", "comparisons"}), "selftest optimizer group"
            )
            names.append(group["group"])
            _selftest_comparisons(group["comparisons"], graph=False)
        if names != [
            "master_parameters",
            "first_moments",
            "second_moments",
            "first_beta_product",
            "second_beta_product",
        ]:
            raise CanonicalReferenceError("selftest optimizer groups are incomplete or unordered")
        state = closed_identity_document(
            step["expected_state"],
            frozenset(
                {
                    "parameters",
                    "optimizer_state",
                    "optimizer_state_tensorpack",
                    "neuron_reset_ledger",
                }
            ),
            "selftest expected state",
        )
        for reference in state.values():
            artifact_reference_from_document(reference)
    if indices != ["1", "2", "3", "4"]:
        raise CanonicalReferenceError("selftest optimizer steps must be the ordered four applies")


def _selftest_optimizer_variants(value: object, artifact_digests: set[str]) -> None:
    variants: list[object] = []
    for raw_variant in _selftest_array(value, "selftest optimizer variants"):
        variant = closed_identity_document(
            raw_variant,
            frozenset({"optimizer_variant", "source_case_manifest", "steps"}),
            "selftest optimizer variant",
        )
        variants.append(variant["optimizer_variant"])
        reference = artifact_reference_from_document(variant["source_case_manifest"])
        if (
            reference.contract_id != "kamerton:case_manifest:1.0"
            or reference.sha256 not in artifact_digests
        ):
            raise CanonicalReferenceError(
                "selftest optimizer variant must name a retained case manifest"
            )
        _selftest_optimizer_steps(variant["steps"])
    if variants != ["adamw32", "hybrid_blockwise_adamw8bit"]:
        raise CanonicalReferenceError(
            "selftest optimizer variants must retain AdamW32 then hybrid q8"
        )


def _selftest_route_templates(value: object, artifact_digests: set[str]) -> None:
    pairs: list[tuple[object, object]] = []
    for raw_template in _selftest_array(value, "selftest route templates"):
        template = closed_identity_document(
            raw_template, frozenset({"numeric_mode", "row"}), "selftest route template"
        )
        row = closed_identity_document(
            template["row"],
            frozenset(
                {
                    "fixture_id",
                    "purpose",
                    "contract_id",
                    "input_sha256",
                    "comparison",
                }
            ),
            "selftest route row",
        )
        name = row["fixture_id"]
        pairs.append((name, template["numeric_mode"]))
        if (
            row["purpose"] != name
            or row["contract_id"] != _SELFTEST_CONTRACT
            or type(row["input_sha256"]) is not str
            or row["input_sha256"] not in artifact_digests
        ):
            raise CanonicalReferenceError("selftest route row identity or input is invalid")
        graph = name == "graph_case1a_forward_backward"
        comparison = closed_identity_document(
            row["comparison"],
            frozenset(
                {
                    "kind",
                    "comparisons" if graph else "variants",
                }
            ),
            "selftest route comparison",
        )
        if comparison["kind"] != "numerical":
            raise CanonicalReferenceError("selftest route comparison must be numerical")
        if graph:
            _selftest_comparisons(comparison["comparisons"], graph=True)
        else:
            _selftest_optimizer_variants(comparison["variants"], artifact_digests)
    if pairs != [
        (name, mode)
        for name in ("graph_case1a_forward_backward", "optimizer_apply_kat")
        for mode in ("bf16", "fp32")
    ]:
        raise CanonicalReferenceError(
            "selftest route templates must be the ordered two-by-two inventory"
        )


__all__ = ["expand_authenticated_selftest_inventory", "selftest_manifest_document"]


_REQUIRED_ROUTE_TEMPLATE_COUNT = 2


def expand_authenticated_selftest_inventory(
    inventory: Mapping[str, object], execution_routes: tuple[Mapping[str, object], ...]
) -> bytes:
    """Apply python_triton's exact retained route expansion after the caller's designated decode.

    ``inventory`` is the document of the exact payload already authenticated by
    decode_selftest_fixture_manifest; execution routes are engine-owned admitted records.
    This is a representation projection, never an alternate inventory reader.
    """
    rows = deepcopy(cast(list[dict[str, Any]], inventory["common_rows"]))
    templates = cast(list[dict[str, Any]], inventory["route_templates"])
    route_digests: set[str] = set()
    for route in execution_routes:
        execution = dict(route)
        digest = hashlib.sha256(rfc8785.dumps(cast(Any, execution))).hexdigest()
        if digest in route_digests:
            raise ValueError("selftest expansion requires unique admitted execution routes")
        route_digests.add(digest)
        selected = [
            template
            for template in templates
            if template["numeric_mode"] == execution["compute_dtype"]
        ]
        if len(selected) != _REQUIRED_ROUTE_TEMPLATE_COUNT:
            raise ValueError("selftest expansion requires both authenticated templates per route")
        for template in selected:
            row = deepcopy(template["row"])
            row["fixture_id"] += "__" + digest
            row["comparison"]["admitted_route"] = execution
            rows.append(row)
    if not execution_routes:
        raise ValueError("selftest expansion requires a nonempty admitted route set")
    rows.sort(key=lambda row: cast(str, row["fixture_id"]))
    return rfc8785.dumps(rows)
