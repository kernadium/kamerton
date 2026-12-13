"""Shared test-only rejected metadata; no answers, corpus loader or compatibility reader."""

from typing import Any

import rfc8785

from kamerton_canonical.runner.protocol.artifact_identity import (
    CASE_MANIFEST_CONTRACT,
    SUITE_MANIFEST_CONTRACT,
)
from kamerton_canonical.runner.selftest.selftest_fixture_records import (
    _COMMON_ENCODINGS,
    _SELFTEST_CONTRACT,
)


def rejected_fixture_manifest(kind: str, fault: str) -> bytes:
    """Keep namespace and generation-shape refusal independent of archived external files."""
    generation = {
        "reference_revision": "1" * 40,
        "decision_set_sha256": "2" * 64,
        "decision_bindings": [],
        "generator_id": "authored_rejected_metadata",
        "generator_revision_sha256": "3" * 64,
        "canonical_numerics_id": "authored_not_a_numerical_answer",
        "runtime_attestation_sha256": "4" * 64,
        "input_sha256": [],
    }
    documents: dict[str, dict[str, Any]] = {
        "case": {
            "contract_id": CASE_MANIFEST_CONTRACT,
            "roster_id": "1a",
            "case_id": "authored_rejected_case",
            "variant_id": "authored_rejected_variant",
            "numeric_mode": "bf16",
            "artifact_set_kind": "golden_case",
            "golden_status": "v1",
            "generation_identity": generation,
            "artifacts": [],
            "comparison_sites": ["prediction"],
        },
        "suite": {
            "contract_id": SUITE_MANIFEST_CONTRACT,
            "suite_id": "authored_rejected_suite",
            "golden_status": "v1",
            "generation_identity": generation,
            "cases": [],
            "diagnostics": [],
            "outputs": [],
        },
        "inventory": {
            "contract_id": _SELFTEST_CONTRACT,
            "artifact_set_kind": "selftest_fixture_inventory",
            "generation_identity": generation,
            "common_rows": [],
            "common_output_encoding": dict(_COMMON_ENCODINGS),
            "artifacts": [],
            "retained_suite": {},
            "route_sources": [],
            "route_templates": [],
        },
    }
    document = documents[kind]
    if fault == "namespace":
        document["contract_id"] = document["contract_id"].replace("kamerton:", "foreign:", 1)
    elif fault != "generation":
        raise ValueError("authored rejection control requires a named fault")
    return rfc8785.dumps(document)
