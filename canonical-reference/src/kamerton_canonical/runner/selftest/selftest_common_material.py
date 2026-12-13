"""Materialize common selftest inputs from retained independent known answers.

This is fixture generation, not a selftest execution path. Expected bytes are
copied from retained answers; no conversion, permutation or sampler is called.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Final, cast

import rfc8785

from ...configuration.initialization_input import initialization_input_bytes
from ...errors import CanonicalReferenceError
from ..protocol.artifact_identity import ArtifactReference, CaseManifest
from ..protocol.initialization_record import (
    INITIALIZATION_CONTRACT_ID,
    decode_initialization_record,
)
from ..suite.suite_artifact_writer import JSON_MEDIA_TYPE, PROTOCOL_CONTRACT, SuiteObjectWriter
from ..suite.suite_records import decode_case_manifest

SCALAR_ASSET_PATH: Final = "spec/assets/conversion-kat/scalar-conversion-kat.v1.json"
STRICT_MATH_PATH: Final = "canonical-reference/tests/fixtures/strict_math/strict-math-kats.json"
SCALAR_CONTRACT: Final = "kamerton:scalar_conversion_kat:1.0"

# Official Random123 Philox4x32-10 vectors already retained by the product tests
# (test_random_number_generation.py, and Julia random_number_generation_tests.jl).
# These independent answers are deliberately not obtained from product execution.
_PERMUTATION_VECTORS: Final = (
    ((0, 0, 0, 0), (0, 0), (0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8)),
    (
        (0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF),
        (0xFFFFFFFF, 0xFFFFFFFF),
        (0x408F276D, 0x41C83B0E, 0xA20BC7C6, 0x6D5451FD),
    ),
    (
        (0x243F6A88, 0x85A308D3, 0x13198A2E, 0x03707344),
        (0xA4093822, 0x299F31D0),
        (0xD16CFE09, 0x94FDCCEB, 0x5001E420, 0x24126EA1),
    ),
)


def authenticated_fixture_bytes(root: Path, path: str, byte_count: int, sha256: str) -> bytes:
    """Read a retained fixture only after its complete immutable identity matches."""

    source = root / path
    if source.is_symlink() or not source.is_file():
        raise CanonicalReferenceError(f"selftest fixture is not a regular file: {path}")
    payload = source.read_bytes()
    if len(payload) != byte_count or hashlib.sha256(payload).hexdigest() != sha256:
        raise CanonicalReferenceError(f"selftest fixture identity mismatch: {path}")
    return payload


def _input_bytes(root: Path, relative: str) -> bytes:
    """Read a declared generator input; independent KATs check its numerical facts."""
    path = root / relative
    if path.is_symlink() or not path.is_file():
        raise CanonicalReferenceError(f"selftest input is not a regular file: {relative}")
    return path.read_bytes()


def add_selftest_json(
    writer: SuiteObjectWriter, role: str, document: object, input_sha256: tuple[str, ...] = ()
) -> ArtifactReference:
    """Retain one generated protocol object in the existing canonical CAS writer."""

    return writer.add(
        rfc8785.dumps(cast(Any, document)),
        role=role,
        contract_id=PROTOCOL_CONTRACT,
        media_type=JSON_MEDIA_TYPE,
        input_sha256=input_sha256,
    )


def exact_selftest_row(
    fixture_id: str,
    contract_id: str,
    input_reference: ArtifactReference,
    expected_reference: ArtifactReference,
) -> dict[str, object]:
    """Project the closed five-field PROTOCOL-001 exact-bytes roster record."""

    return {
        "fixture_id": fixture_id,
        "purpose": fixture_id,
        "contract_id": contract_id,
        "input_sha256": input_reference.sha256,
        "comparison": {"kind": "exact_bytes", "expected_sha256": expected_reference.sha256},
    }


def _expected_bytes(
    writer: SuiteObjectWriter,
    role: str,
    payload: bytes,
    source: ArtifactReference,
) -> ArtifactReference:
    return writer.add(
        payload,
        role=role,
        contract_id=source.contract_id,
        media_type="application/octet-stream",
        input_sha256=(source.sha256,),
    )


def permutation_row(writer: SuiteObjectWriter) -> dict[str, object]:
    """Retain the three official input vectors and their twelve little-endian words."""

    fixture_id = "random_permutation_kat"
    document = {
        "contract_id": PROTOCOL_CONTRACT,
        "fixture_id": fixture_id,
        "output_encoding": "uint32_little_endian_vector_order",
        "vectors": [
            {
                "counter_words": [f"{word:08x}" for word in counter],
                "key_words": [f"{word:08x}" for word in key],
            }
            for counter, key, _ in _PERMUTATION_VECTORS
        ],
    }
    source = add_selftest_json(writer, fixture_id, document)
    expected = b"".join(
        word.to_bytes(4, "little") for _, _, words in _PERMUTATION_VECTORS for word in words
    )
    answer = _expected_bytes(writer, f"{fixture_id}_expected", expected, source)
    return exact_selftest_row(fixture_id, PROTOCOL_CONTRACT, source, answer)


def scalar_row(writer: SuiteObjectWriter, root: Path) -> dict[str, object]:
    """Copy scalar destination bits in UTF-8 route order and retained vector order."""

    fixture_id = "dtype_scalar_conversion_kat"
    payload = _input_bytes(root, SCALAR_ASSET_PATH)
    document = json.loads(payload)
    source = writer.add(
        payload,
        role=fixture_id,
        contract_id=SCALAR_CONTRACT,
        media_type=JSON_MEDIA_TYPE,
    )
    # Bit strings are retained answers, not inputs to a floating-point conversion.
    routes = document["routes"]
    expected = b"".join(
        bytes.fromhex(vector["expected_destination_bits"])[::-1]
        for route_id in sorted(routes, key=lambda value: value.encode("utf-8"))
        for vector in routes[route_id]["vectors"]
    )
    answer = _expected_bytes(writer, f"{fixture_id}_expected", expected, source)
    return exact_selftest_row(fixture_id, SCALAR_CONTRACT, source, answer)


def normal_row(writer: SuiteObjectWriter, root: Path) -> dict[str, object]:
    """Extract the four retained accepted N word pairs and independent binary32 answers."""

    fixture_id = "normal_random_numbers_kat"
    payload = _input_bytes(root, STRICT_MATH_PATH)
    document = json.loads(payload)
    strict_source = writer.add(
        payload,
        role="selftest_strict_math_source",
        contract_id=PROTOCOL_CONTRACT,
        media_type=JSON_MEDIA_TYPE,
    )
    cases = document["philox_sampler"]["cases"]
    source = add_selftest_json(
        writer,
        fixture_id,
        {
            "contract_id": PROTOCOL_CONTRACT,
            "fixture_id": fixture_id,
            "output_encoding": "binary32_little_endian_vector_order",
            "strict_math_sha256": strict_source.sha256,
            "operation_order": document["operation_order"],
            "vectors": [
                {
                    "case_id": case["id"],
                    "first_word_bits": case["N"]["first_word_bits"],
                    "second_word_bits": case["N"]["second_word_bits"],
                }
                for case in cases
            ],
        },
        (strict_source.sha256,),
    )
    expected = b"".join(bytes.fromhex(case["N"]["z_bits"])[::-1] for case in cases)
    answer = _expected_bytes(writer, f"{fixture_id}_expected", expected, source)
    return exact_selftest_row(fixture_id, PROTOCOL_CONTRACT, source, answer)


def retain_selftest_artifact(
    writer: SuiteObjectWriter,
    root: Path,
    reference: ArtifactReference,
) -> bytes:
    """Copy an authenticated retained artifact without changing its content identity."""

    payload = authenticated_fixture_bytes(
        root,
        reference.path,
        int(reference.byte_count),
        reference.sha256,
    )
    writer.add(
        payload,
        role=reference.role,
        contract_id=reference.contract_id,
        media_type=reference.media_type,
        input_sha256=(reference.sha256,),
    )
    return payload


def _initialization_case(
    writer: SuiteObjectWriter,
    golden_root: Path,
    case_reference: ArtifactReference,
) -> CaseManifest:

    payload = retain_selftest_artifact(writer, golden_root, case_reference)
    case = decode_case_manifest(
        payload,
        expected_byte_count=int(case_reference.byte_count),
        expected_sha256=case_reference.sha256,
    )
    if case.case_id != "adamw32_four_apply_v1" or case.roster_id != "2a":
        raise CanonicalReferenceError("selftest initialization source must be the retained 2a case")
    return case


def initialization_row(
    writer: SuiteObjectWriter,
    golden_root: Path,
    case_references: tuple[ArtifactReference, ...],
) -> dict[str, object]:
    """Copy variant 2a's mode-independent answer and project its ordinary seed input."""

    cases = tuple(
        _initialization_case(writer, golden_root, reference) for reference in case_references
    )
    if tuple(case.numeric_mode for case in cases) != ("bf16", "fp32"):
        raise CanonicalReferenceError("selftest initialization needs both retained numeric modes")
    case = cases[0]
    artifacts = {artifact.role: artifact for artifact in case.artifacts}
    other_artifacts = {artifact.role: artifact for artifact in cases[1].artifacts}
    configuration = artifacts["configuration"]
    record_reference = artifacts["initialization_record"]
    expected = artifacts["initial_parameters"]
    if any(
        artifacts[role].sha256 != other_artifacts[role].sha256
        or artifacts[role].byte_count != other_artifacts[role].byte_count
        for role in ("initial_parameters", "initialization_record")
    ):
        raise CanonicalReferenceError("selftest initialization answers differ across numeric modes")
    retain_selftest_artifact(writer, golden_root, configuration)
    retain_selftest_artifact(writer, golden_root, expected)
    record_payload = retain_selftest_artifact(writer, golden_root, record_reference)
    record = decode_initialization_record(
        record_payload,
        expected_byte_count=int(record_reference.byte_count),
        expected_sha256=record_reference.sha256,
    )
    if (
        record.parameter_tensorpack.sha256 != expected.sha256
        or record.parameter_tensorpack.byte_count != expected.byte_count
    ):
        raise CanonicalReferenceError(
            "selftest initialization record disagrees with retained parameters"
        )
    initialization = writer.add(
        initialization_input_bytes(int(record.parameter_seed, 16)),
        role="selftest_initialization_input",
        contract_id=INITIALIZATION_CONTRACT_ID,
        media_type=JSON_MEDIA_TYPE,
        input_sha256=(record_reference.sha256,),
    )
    source = add_selftest_json(
        writer,
        "initialization_kat",
        {
            "contract_id": PROTOCOL_CONTRACT,
            "fixture_id": "initialization_kat",
            "configuration": asdict(configuration),
            "initialization_input": asdict(initialization),
            "source_case_manifests": [asdict(reference) for reference in case_references],
            "source_initialization_record": asdict(record_reference),
        },
        (
            *tuple(reference.sha256 for reference in case_references),
            configuration.sha256,
            initialization.sha256,
        ),
    )
    return exact_selftest_row("initialization_kat", INITIALIZATION_CONTRACT_ID, source, expected)


__all__ = [
    "add_selftest_json",
    "authenticated_fixture_bytes",
    "exact_selftest_row",
    "initialization_row",
    "normal_row",
    "permutation_row",
    "retain_selftest_artifact",
    "scalar_row",
]
