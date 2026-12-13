"""Route authority for ordinary measurements that compare, but never rank, a package."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from kamerton_smoke.python_layout import (
    PythonComparisonAnchor,
    PythonLayoutError,
    validate_python_comparison_anchors,
)

from ..forward_session.parameters import session_route_matches
from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    parse_json_bytes,
    read_regular_file,
    require_array,
    require_object,
    require_string,
    sha256_bytes,
)
from ..measurement.capability_contracts import CAPABILITY_DTYPES, DTYPE_PREDICATE_KINDS
from ..preview.comparison_anchors import comparison_anchor_routes, verify_anchor_report_identity
from .identity import PYTORCH_ENGINE_ID, UNRANKED_STATUS, pytorch_device_identity

COMPARISON_LAYOUT_PATH = "spec/python-package-layout.json"

_PREDICATE_FIELDS = {
    "predicate_id",
    "provider_route_id",
    "dtype",
    "predicate_kind",
    "evaluation_classification",
    "unsupported_reason_code",
}


def measurement_engine_status(rows: Iterable[JsonObject], engine_id: str) -> JsonValue:
    """Report registry status; a comparison is an error if it also occurs in the registry."""
    selected = [row for row in rows if row["engine_id"] == engine_id]
    if engine_id == PYTORCH_ENGINE_ID:
        if selected:
            raise BenchmarkError(
                "BENCH_BASELINE_ADMISSION", "comparison appears in engine registry"
            )
        return UNRANKED_STATUS
    if len(selected) != 1:
        raise BenchmarkError(
            "BENCH_BASELINE_ADMISSION", "registered engine is missing or ambiguous"
        )
    return selected[0].get("status")


def _comparison_package(layout: JsonObject) -> PythonComparisonAnchor:
    try:
        anchors = validate_python_comparison_anchors(layout)
    except PythonLayoutError as error:
        raise BenchmarkError("BENCH_ENGINE_LAYOUT", str(error)) from error
    for anchor in anchors:
        if anchor.anchor_id == PYTORCH_ENGINE_ID:
            return anchor
    raise BenchmarkError("BENCH_ENGINE_LAYOUT", "comparison package is absent")


def comparison_layout_route(root: Path, layout: JsonObject, execution: JsonObject) -> JsonObject:
    """Both the package layout and the separate eager comparison roster must admit the route."""
    _comparison_package(layout)
    if session_route_matches(PYTORCH_ENGINE_ID, execution):
        for route in comparison_anchor_routes(root):
            if (
                route.configuration_id == execution["configuration_id"]
                and route.execution_mode == "eager"
            ):
                verify_anchor_report_identity(route, {"requested_execution": execution})
                return {
                    "backend_id": route.backend_id,
                    "provider_id": route.provider_id,
                    "target_id": route.target_id,
                    "device_id": execution["device_id"],
                    "target_identity_scheme": pytorch_device_identity(execution).scheme,
                    "configuration_ids": [route.configuration_id],
                    "ranked": False,
                }
    raise BenchmarkError("BENCH_ROUTE_IDENTITY", "no matching eager comparison configuration")


def _registered_evidence_classes(package: PythonComparisonAnchor, provider: str) -> dict[str, str]:
    questions: dict[str, tuple[str | None, str]] = {
        f"{provider}.{dtype}.{kind}": (dtype, kind)
        for dtype in CAPABILITY_DTYPES
        for kind in DTYPE_PREDICATE_KINDS
    }
    questions[f"{provider}.target_identity_observed"] = (None, "target_identity_observed")
    classes: dict[str, str] = {}
    for row in package.predicate_registrations:
        identity = row.get("predicate_id")
        if not isinstance(identity, str) or identity not in questions or identity in classes:
            raise BenchmarkError(
                "BENCH_ENGINE_LAYOUT", "unknown or duplicate comparison predicate registration"
            )
        evidence_class, reason = (
            row.get("evaluation_classification"),
            row.get("unsupported_reason_code"),
        )
        if (
            row.keys() != _PREDICATE_FIELDS
            or row["provider_route_id"] != provider
            or (row["dtype"], row["predicate_kind"]) != questions[identity]
            or not isinstance(evidence_class, str)
            or evidence_class not in ("runtime_query", "compile_target")
            or not isinstance(reason, str)
            or not reason.strip()
        ):
            raise BenchmarkError(
                "BENCH_ENGINE_LAYOUT", f"invalid comparison predicate registration for {identity}"
            )
        classes[identity] = evidence_class
    if classes.keys() != questions.keys():
        raise BenchmarkError("BENCH_ENGINE_LAYOUT", "missing comparison predicate registration")
    return classes


def verify_comparison_capability_registrations(
    bundle: Path, binding: JsonObject, capabilities: JsonObject, execution: JsonObject
) -> None:
    """Join actual answers to the family layout retained at run time, never the live checkout."""
    path = COMPARISON_LAYOUT_PATH
    payload = read_regular_file(bundle / "route-inputs" / path)
    if binding.get("layout") != {"path": path, "sha256": sha256_bytes(payload)}:
        raise BenchmarkError("BENCH_ENGINE_LAYOUT", "comparison capability layout identity differs")
    package = _comparison_package(parse_json_bytes(payload, "retained Python layout"))
    prefix = ".".join(str(execution[key]) for key in ("engine_id", "backend_id", "provider_id"))
    target_id = f"{prefix}.target_identity_observed"
    classes = _registered_evidence_classes(package, prefix)
    rows = [
        require_object(row, "comparison predicate")
        for row in require_array(capabilities.get("predicate_rows"), "comparison predicates")
    ]
    answers = {require_string(row.get("predicate_id"), "predicate id"): row for row in rows}
    if (
        answers.keys() != classes.keys()
        or len(rows) != len(answers)
        or answers[target_id].get("predicate_value") is not True
    ):
        raise BenchmarkError(
            "BENCH_ROUTE_CAPABILITY", "comparison answers differ from registered predicates"
        )
    for identity, row in answers.items():
        if row.get("predicate_value") != "not_claimed":
            proof = require_object(row.get("evidence_reference"), "comparison predicate evidence")
            if proof.get("provenance_class") != classes[identity]:
                raise BenchmarkError(
                    "BENCH_ROUTE_CAPABILITY", f"unregistered evidence class for {identity}"
                )
