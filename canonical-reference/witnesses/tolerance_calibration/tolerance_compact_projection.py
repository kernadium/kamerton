"""Reproduce the compact admitted tolerance representation, without numerical evaluation.

This promotes the original two-stage projection. Its external full-input record remains
an independently authenticated numerical result; this command only selects existing
fields and copies stored words. It never recalibrates a limit or admits new evidence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from collections import defaultdict
from collections.abc import Iterator, Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

import rfc8785
from kamerton_benchmark.storage.queue_authority import inherited_authority_descriptors

from kamerton_canonical.diagnostics.gradient_row_evidence import comparison_policy
from kamerton_canonical.diagnostics.tolerance_comparison_identity import calibrated_comparison_id
from kamerton_canonical.diagnostics.tolerance_contract import _parse_tolerance_json_integer
from kamerton_canonical.runner.artifacts.content_store import ContentAddressedBundle
from kamerton_canonical.runner.tolerance_evidence.tolerance_projection import JoinedProjectionRole
from kamerton_canonical.tensorpack import (
    TensorDType,
    TensorPackResourceBudget,
    TensorRecord,
    decode_tensorpack,
    encode_tensorpack,
)
from witnesses.pytorch_witnesses.pytorch_suite import WitnessSuite, load_current_witness_suite
from witnesses.tolerance_calibration.tolerance_calibration_assets import (
    CalibrationRoleAuthority,
    calibration_file_stamp,
)
from witnesses.tolerance_calibration.tolerance_case_inputs import _canonical_families

# Any: authenticated calibration JSON contains heterogeneous nested numerical records.
type Row = dict[str, Any]

_REGISTRY_PATH = "spec/assets/tolerance/calibration.json"
_DATA_ROOT = "docs/evidence/goldens/tolerance-calibration"
_QUERY = (
    "fromstream(2|truncate_stream(inputs)) | "
    "{identity,canonical,center,allowance,count,exact_kind,exact_predicate,comparison_id,"
    "r1_asset_sha256,owning_asset_sha256,owning_comparison_semantics,control_gaps,"
    "control_screen_met,policy_A_label}"
)


def _record(document: Row) -> TensorRecord:
    record = TensorRecord(
        name=document["name"],
        dtype=TensorDType[document["dtype"].upper()],
        shape=tuple(document["shape"]),
        payload=bytes.fromhex(document["payload_hex"]),
    )
    if hashlib.sha256(record.payload).hexdigest() != document["payload_sha256"]:
        raise ValueError("full calibration record payload checksum differs")
    return record


def _original_rows(path: Path, reference: Mapping[str, object], jq: Path) -> Iterator[Row]:
    before = calibration_file_stamp(path)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if path.stat().st_size != reference["byte_count"] or digest != reference["sha256"]:
        raise ValueError("original full numerical input checksum/extent differs")
    with subprocess.Popen(
        [str(jq), "-cn", "--stream", _QUERY, str(path)],
        stdout=subprocess.PIPE,
        text=True,
        pass_fds=inherited_authority_descriptors(),
    ) as process:
        try:
            if process.stdout is None:
                raise ValueError("original calibration stream is unavailable")
            for line in process.stdout:
                yield cast(Row, json.loads(line, parse_int=_parse_tolerance_json_integer))
            if process.wait() != 0:
                raise ValueError("original calibration stream failed")
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=10)
    if calibration_file_stamp(path) != before:
        raise ValueError("original full numerical input changed during projection")


def _canonical_records(
    suite: WitnessSuite, selected: set[tuple[str, ...]]
) -> dict[tuple[str, ...], TensorRecord]:
    canonical: dict[tuple[str, ...], TensorRecord] = {}
    for case in suite.cases:
        if case.manifest.numeric_mode not in ("bf16", "fp32"):
            continue
        for index, phase in enumerate(case.phases):
            for family, records in _canonical_families(suite, case, index).items():
                for record in records:
                    identity = (
                        case.manifest.case_id,
                        case.manifest.roster_id,
                        case.manifest.numeric_mode,
                        phase.phase_id,
                        family,
                        record.name,
                    )
                    if identity in selected:
                        if identity in canonical:
                            raise ValueError("current canonical role is duplicated")
                        canonical[identity] = record
    if set(canonical) != selected:
        raise ValueError("current canonical stores do not cover the exact finite selector")
    return canonical


def _compact_row(original: Row, canonical: TensorRecord, owner: str) -> Row:
    row = {key: original[key] for key in ("identity", "control_screen_met", "control_gaps")}
    row.update(
        comparison_id=calibrated_comparison_id(*original["identity"][4:]), owning_asset_sha256=owner
    )
    if original["control_screen_met"] is not True:
        if original["control_screen_met"] is not False or not original["control_gaps"]:
            raise ValueError("unqualified role lacks its original explicit control gaps")
        return row
    row["canonical"] = {
        "name": canonical.name,
        "dtype": canonical.dtype.name.lower(),
        "shape": list(canonical.shape),
        "payload_sha256": hashlib.sha256(canonical.payload).hexdigest(),
    }
    row["check_type"] = original["exact_kind"] or "rms"
    allowance = original["allowance"]
    for destination, source in (
        ("limit", "limit"),
        ("maximum_profile_rms_error", "maximum_rms_error"),
        ("maximum_profile_store_error", "maximum_store_error"),
        ("storage_floor", "floor"),
    ):
        row[destination] = None if allowance is None else allowance[source]
        if (
            allowance is not None
            and type(allowance[source]) is float
            and row[destination].hex() != allowance[source].hex()
        ):
            raise ValueError("compact scalar projection changed floating-point bits")
    if (allowance is None) != (row["check_type"] == "cohort"):
        raise ValueError("original allowance/check kind relationship differs")
    count = original["count"]
    row["bf16_count"] = (
        None
        if count is None
        else {
            **{
                key: count[key]
                for key in (
                    "permitted_count",
                    "empirical_permitted_count",
                    "variant_mismatch_counts",
                )
            },
            "analytic_permitted_count": count["revision_one_permitted_count"],
        }
    )
    row["disclosure"] = original["policy_A_label"]
    row["center_tensorpack"] = None
    return row


def _center_bundle(
    groups: Mapping[tuple[str, ...], list[tuple[Row, TensorRecord]]],
) -> tuple[list[Row], ContentAddressedBundle]:
    """Copy the original H1 words into the existing scoped CAS representation."""
    bundle = ContentAddressedBundle()
    centers: list[Row] = []
    for identity, members in sorted(groups.items()):
        records = tuple(
            sorted((record for _, record in members), key=lambda record: record.name.encode())
        )
        if len({record.name for record in records}) != len(records):
            raise ValueError("compact center group repeats a stored name")
        raw = encode_tensorpack(records)
        reference = asdict(bundle.add_object(raw))
        restored = decode_tensorpack(
            raw,
            expected_sha256=reference["sha256"],
            resource_budget=TensorPackResourceBudget(
                maximum_file_byte_count=len(raw),
                maximum_total_payload_byte_count=len(raw),
                maximum_tensor_count=len(records),
            ),
        )
        if restored != records:
            raise ValueError("compact center projection changed stored tensor words")
        for row, _ in members:
            row["center_tensorpack"] = len(centers)
        centers.append(
            {"identity": list(identity), "tensorpack": reference, "record_count": len(records)}
        )
    return centers, bundle


def project_compact_registry(
    root: Path,
    full_input: Path,
    jq: Path,
) -> tuple[bytes, ContentAddressedBundle]:
    """Verify original stores and semantics before rebinding any current asset locator."""
    selector = cast(Row, comparison_policy(root))["normative_value"]["scope"][
        "calibrated_inventory"
    ]
    selected = {tuple(identity) for identity in selector}
    full_reference = cast(Row, json.loads((root / _REGISTRY_PATH).read_bytes()))[
        "full_numerical_inputs"
    ]
    suite = load_current_witness_suite(root)
    canonical = _canonical_records(suite, selected)
    cases = {
        (case.manifest.roster_id, case.manifest.numeric_mode): case
        for case in suite.cases
        if case.manifest.numeric_mode in ("bf16", "fp32")
    }
    authority = CalibrationRoleAuthority(suite)
    rows: list[Row] = []
    groups: dict[tuple[str, ...], list[tuple[Row, TensorRecord]]] = defaultdict(list)
    seen: set[tuple[str, ...]] = set()
    for original in _original_rows(full_input, full_reference, jq):
        identity = tuple(original["identity"])
        if identity not in selected or identity in seen:
            raise ValueError("full numerical input has a foreign or repeated role")
        seen.add(identity)
        stored, center = _record(original["canonical"]), _record(original["center"])
        if stored != canonical[identity] or (stored.name, stored.dtype, stored.shape) != (
            center.name,
            center.dtype,
            center.shape,
        ):
            raise ValueError("original/current canonical words or center representation differ")
        role = JoinedProjectionRole(cast(Any, identity), stored, center, center, ())
        owner, semantics, _, _ = authority.resolve(cases[(identity[1], identity[2])], role)
        # Locators may change with metadata; every original mathematical leaf must agree.
        if rfc8785.dumps(original["owning_comparison_semantics"]) != semantics:
            raise ValueError("current owning comparison semantics differ from original evidence")
        row = _compact_row(original, stored, owner)
        if row["control_screen_met"] and center.payload != stored.payload:
            groups[identity[:5]].append((row, center))
        rows.append(row)
    if seen != selected:
        raise ValueError("full numerical input omits selected roles")
    centers, bundle = _center_bundle(groups)
    document = {
        "schema": "kamerton:tolerance_calibration:1.0",
        "decision_id": "TOL-001",
        "full_numerical_inputs": full_reference,
        "center_tensorpacks": centers,
        "rows": rows,
    }
    return rfc8785.dumps(document), bundle


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository-root", type=Path, required=True)
    parser.add_argument("--full-input", type=Path, required=True)
    parser.add_argument("--jq", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    arguments = parser.parse_args()
    root = arguments.repository_root.resolve(strict=True)
    payload, bundle = project_compact_registry(
        root, arguments.full_input.resolve(strict=True), arguments.jq
    )
    if arguments.check:
        bundle.check(root / _DATA_ROOT)
        if (root / _REGISTRY_PATH).read_bytes() != payload:
            raise ValueError(
                "compact representation differs: regenerate from the original numerical input; "
                "never hand-restamp it"
            )
    else:
        bundle.publish(root / _DATA_ROOT)
        (root / _REGISTRY_PATH).write_bytes(payload)


if __name__ == "__main__":
    main()
