"""Shared distinct-CAS H1 manifest builders for PyTorch lifecycle and collection tests."""

import hashlib
import struct
from collections.abc import Mapping
from dataclasses import asdict
from typing import Any, Literal, cast

from kamerton_canonical.runner.artifacts.content_store import ContentAddressedBundle
from kamerton_canonical.tensorpack import TensorDType, TensorRecord
from witnesses.pytorch_lifecycle.pytorch_lifecycle_evidence import _record
from witnesses.pytorch_lifecycle.pytorch_lifecycle_records import StoredArray
from witnesses.pytorch_lifecycle.pytorch_lifecycle_transport import (
    FOUR_APPLY_PHASE_COUNT,
    tensor_reference,
)

type TestCaseKind = Literal["graph_only", "single_apply", "four_apply"]


def _stored_site(bundle: ContentAddressedBundle, label: str, value: float) -> dict[str, object]:
    return _record(bundle, StoredArray(label, "fp32", (1,), struct.pack("<f", value)))


def _graph_site(bundle: ContentAddressedBundle, label: str, word: int) -> dict[str, object]:
    record = TensorRecord(
        name=label, dtype=TensorDType.BF16, shape=(), payload=struct.pack("<H", word)
    )
    return tensor_reference(bundle, record)


def _state_document(bundle: ContentAddressedBundle, prefix: str, seed: int) -> dict[str, object]:
    return {
        "identity": "s" * 64,
        "configuration_identity": "c" * 64,
        "initialization_identity": "i" * 64,
        "update_count": str(seed),
        "records": [_stored_site(bundle, f"{prefix}.rec", seed + 0.25)],
        "decoded_logical_moments": [_stored_site(bundle, f"{prefix}.mom", seed + 0.5)],
    }


def _step_document(
    bundle: ContentAddressedBundle, tag: str, base: int, index: int
) -> dict[str, object]:
    return {
        "training_input_identity": "t" * 64,
        "optimizer_input_identity": "o" * 64,
        "before_state_identity": "b" * 64,
        "frozen_cohorts": [],
        "graph_leg": "leg",
        "forward": [_graph_site(bundle, f"{tag}.step{index}.fwd", 0x3F80 + base + 2 + 2 * index)],
        "backward": [_graph_site(bundle, f"{tag}.step{index}.bwd", 0x3F80 + base + 3 + 2 * index)],
        "state": _state_document(bundle, f"{tag}.step{index}", base + 20 + 2 * index),
    }


def _reset_document(bundle: ContentAddressedBundle, tag: str, base: int) -> dict[str, object]:
    return {
        "material_identity": "m" * 64,
        "material_source_kind": "fixture",
        "authority_identity": "a" * 64,
        "initialization_identity": "i" * 64,
        "seed_identity": "d" * 64,
        "prng_semantics_id": "prng",
        "action_identity": "x" * 64,
        "expected_material_identity": "e" * 64,
        "slices": [
            {
                "block_number": "0",
                "intermediate_index": "0",
                "generation": "1",
                "records": [_stored_site(bundle, f"{tag}.reset.slice", base + 4.25)],
            }
        ],
        "before_state_identity": "b" * 64,
        "input_identity": "p" * 64,
        "event_identity": "v" * 64,
        "selected_cohorts": ["0"],
        "state": _state_document(bundle, f"{tag}.reset", base + 30),
    }


def distinct_case_document(
    bundle: ContentAddressedBundle,
    roster: str,
    base: int,
    *,
    case_kind: TestCaseKind,
) -> dict[str, object]:
    """Build one schema-valid H1 case with unique CAS objects at every tensor and authority site."""
    tag = f"r{roster.replace('-', '_')}"
    auth_bytes = f'{{"roster":"{roster}"}}'.encode()
    auth_ref = asdict(bundle.add_object(auth_bytes))
    authorities: list[dict[str, object]] = [
        {
            "role": "declared_input",
            "path": f"{roster}.json",
            "sha256": hashlib.sha256(auth_bytes).hexdigest(),
            "retained_input": auth_ref,
            "scope": "authenticated exact declared input bytes",
        },
        {
            "role": "reset_slice_carrier_identity_only",
            "path": f"{roster}.tpk",
            "sha256": "2" * 64,
            "retained_input": None,
            "scope": "carrier identity only",
        },
    ]
    if case_kind == "graph_only":
        phases = ["phase01"]
        initial_state: dict[str, object] | None = None
        graph_only: dict[str, object] | None = {
            "forward": [_graph_site(bundle, f"{tag}.gonly.fwd", 0x3F80 + base)],
            "backward": [_graph_site(bundle, f"{tag}.gonly.bwd", 0x3F80 + base + 1)],
        }
        steps: list[dict[str, object]] = []
        reset: dict[str, object] | None = None
    else:
        step_count = FOUR_APPLY_PHASE_COUNT if case_kind == "four_apply" else 1
        phases = [f"apply{index + 1:02d}" for index in range(step_count)]
        initial_state = _state_document(bundle, f"{tag}.init", base + 10)
        graph_only = None
        steps = [_step_document(bundle, tag, base, index) for index in range(step_count)]
        reset = _reset_document(bundle, tag, base) if case_kind == "four_apply" else None
    return {
        "suite_identity": "a" * 64,
        "case_manifest_identity": f"{base:064x}",
        "roster_id": roster,
        "case_id": f"case_{roster}",
        "variant_id": "v1",
        "numeric_mode": "bf16",
        "declared_phase_ids": phases,
        "declared_comparison_sites": ["loss"],
        "comparison_scope": "declared sites",
        "configuration": "cfg",
        "batch_identity": "u" * 64,
        "input": _stored_site(bundle, f"{tag}.input", base + 1.0),
        "target": _stored_site(bundle, f"{tag}.target", base + 2.0),
        "initial_parameters": [_stored_site(bundle, f"{tag}.param", base + 3.0)],
        "initial_state": initial_state,
        "input_authorities": authorities,
        "graph_only": graph_only,
        "steps": steps,
        "reset": reset,
    }


def h1_manifest_document(
    cases: list[dict[str, object]],
    *,
    implementation: Mapping[str, object] | None = None,
) -> dict[str, Any]:
    """Wrap distinct-CAS cases into one closed H1 manifest with matching phase counts."""
    graph_state_count = sum(len(cast(list[object], case["declared_phase_ids"])) for case in cases)
    return {
        "evidence_kind": "first_independent_declared_stored_graph_lifecycle",
        "claim_boundary": "one evaluator only",
        "profile": "stored",
        "profile_store_boundaries": ["graph"],
        "runtime": {"device": "cpu"},
        "implementation": {} if implementation is None else dict(implementation),
        "case_count": str(len(cases)),
        "graph_state_count": str(graph_state_count),
        "cases": cases,
        "shared_input_scope": "declared",
    }
