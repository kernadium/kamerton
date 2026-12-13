"""Materialize a separate shared selftest object set without executing golden cases."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Final, final

from ...errors import CanonicalReferenceError
from ..artifacts.content_store import ContentAddressedBundle, object_path_for_sha256
from ..current_answers.placement import answer_directory
from ..protocol.artifact_identity import ArtifactReference, GenerationIdentity, SuiteManifest
from ..protocol.protocol_records import decode_selftest_fixture_manifest
from ..suite.suite_artifact_writer import PROTOCOL_CONTRACT, SuiteObjectWriter
from ..suite.suite_authority import (
    GENERATOR_ID,
    RUNTIME_ATTESTATION_CONTRACT,
    RUNTIME_ATTESTATION_MEDIA_TYPE,
    GenerationProducer,
    build_generation_identity,
    generation_identity_payload,
)
from ..suite.suite_records import decode_suite_manifest
from .selftest_common_material import (
    SCALAR_ASSET_PATH,
    STRICT_MATH_PATH,
    add_selftest_json,
    authenticated_fixture_bytes,
    initialization_row,
    normal_row,
    permutation_row,
    retain_selftest_artifact,
    scalar_row,
)
from .selftest_route_material import route_templates

_STATUS_PATH: Final = "spec/canonical-reference-status.json"
_GOLDEN_ROOT: Final = "docs/evidence/goldens/v1"


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class GeneratedSelftestMaterial:
    """Carry generated fixture bytes and their single content-addressed entry point."""

    generation_identity: GenerationIdentity
    bundle: ContentAddressedBundle
    manifest_reference: ArtifactReference
    emission_order: tuple[str, ...]

    def files(self) -> dict[str, bytes]:
        """Expose one stable inventory entry point alongside its runtime CAS objects."""
        files = self.bundle.snapshot()
        files["manifest.json"] = files[self.manifest_reference.path]
        return files


def _retained_suite(
    source_root: Path,
) -> tuple[SuiteManifest, dict[str, Any]]:
    """Resolve the retained suite through its committed current locator."""

    # Resolve the current semantic input, then authenticate every referenced data payload.
    try:
        status_payload = (source_root / _STATUS_PATH).read_bytes()
    except OSError as error:
        raise CanonicalReferenceError(str(error)) from error
    locator = json.loads(status_payload)["suite_manifest"]
    relative_path = object_path_for_sha256(locator["sha256"])
    if locator["path"] != _GOLDEN_ROOT + "/" + relative_path:
        raise CanonicalReferenceError("current suite locator differs from its logical CAS path")
    suite_payload = authenticated_fixture_bytes(
        answer_directory(source_root, _GOLDEN_ROOT),
        relative_path,
        locator["byte_count"],
        locator["sha256"],
    )
    suite = decode_suite_manifest(
        suite_payload,
        expected_byte_count=locator["byte_count"],
        expected_sha256=locator["sha256"],
    )
    return suite, locator


def _common_rows(
    writer: SuiteObjectWriter,
    source_root: Path,
    suite: SuiteManifest,
) -> list[dict[str, object]]:
    """Materialize the fixed common fixture inventory in its required bytewise order."""

    initialization_cases = tuple(case.manifest for case in suite.cases if case.roster_id == "2a")
    common_rows = [
        scalar_row(writer, source_root),
        initialization_row(
            writer, answer_directory(source_root, _GOLDEN_ROOT), initialization_cases
        ),
        normal_row(writer, source_root),
        permutation_row(writer),
    ]
    common_rows.sort(key=lambda row: str(row["fixture_id"]).encode("utf-8"))
    return common_rows


def _route_sources(
    writer: SuiteObjectWriter, golden_root: Path, suite: SuiteManifest
) -> list[dict[str, object]]:
    sources: list[dict[str, object]] = []
    for case in suite.cases:
        if case.roster_id in {"1a", "2a", "2b", "3"}:
            retain_selftest_artifact(writer, golden_root, case.manifest)
            sources.append(
                {
                    "roster_id": case.roster_id,
                    "numeric_mode": case.numeric_mode,
                    "manifest": asdict(case.manifest),
                }
            )
    return sources


def generate_selftest_material(
    *,
    source_root: Path,
    reference_revision: str | None,
    runtime_attestation_payload: bytes,
) -> GeneratedSelftestMaterial:
    """Copy independent common answers and reference the retained route-case inventory.

    This fixture inventory is not an engine's full roster. Route expansion belongs
    to the build declaration and must include both mandatory rows for every route.
    """

    identity = build_generation_identity(
        source_root=source_root,
        reference_revision=reference_revision,
        runtime_attestation_payload=runtime_attestation_payload,
        producer=GenerationProducer(
            generator_id=GENERATOR_ID,
            input_files=tuple(sorted((_STATUS_PATH, SCALAR_ASSET_PATH, STRICT_MATH_PATH))),
            executing_source_root=Path(__file__).resolve().parents[5],
        ),
    )
    writer = SuiteObjectWriter(identity)
    writer.add(
        runtime_attestation_payload,
        role="runtime_attestation",
        contract_id=RUNTIME_ATTESTATION_CONTRACT,
        media_type=RUNTIME_ATTESTATION_MEDIA_TYPE,
    )
    suite, locator = _retained_suite(source_root)
    common_rows = _common_rows(writer, source_root, suite)
    route_sources = _route_sources(writer, answer_directory(source_root, _GOLDEN_ROOT), suite)
    templates = route_templates(writer, answer_directory(source_root, _GOLDEN_ROOT), suite)
    # These are retained suite references, not newly generated expected tensors.
    # The original store is explicitly named; no missing object is passed off as
    # a member of this separate generated CAS image.
    reference = add_selftest_json(
        writer,
        "selftest_fixture_manifest",
        {
            "contract_id": PROTOCOL_CONTRACT,
            "artifact_set_kind": "selftest_fixture_inventory",
            "generation_identity": json.loads(generation_identity_payload(identity)),
            "common_rows": common_rows,
            "common_output_encoding": {
                "dtype_scalar_conversion_kat": (
                    "little_endian_words_utf8_route_order_retained_vector_order"
                ),
                "initialization_kat": "retained_parameter_tensorpack",
                "normal_random_numbers_kat": "binary32_little_endian_vector_order",
                "random_permutation_kat": "uint32_little_endian_vector_order",
            },
            "artifacts": [asdict(artifact) for artifact in writer.references()],
            "retained_suite": {"root": _GOLDEN_ROOT, "manifest": locator},
            "route_sources": route_sources,
            "route_templates": templates,
        },
        (locator["sha256"],),
    )
    decode_selftest_fixture_manifest(
        writer.bundle.snapshot()[reference.path],
        expected_byte_count=int(reference.byte_count),
        expected_sha256=reference.sha256,
    )
    return GeneratedSelftestMaterial(
        generation_identity=identity,
        bundle=writer.bundle,
        manifest_reference=reference,
        emission_order=writer.emission_order(),
    )


def verify_selftest_material_replay(
    generated: GeneratedSelftestMaterial,
    replay: GeneratedSelftestMaterial,
) -> None:
    """Require independent materialization to reproduce the complete object image."""

    if (
        generated.bundle.snapshot() != replay.bundle.snapshot()
        or generated.manifest_reference != replay.manifest_reference
        or generated.emission_order != replay.emission_order
    ):
        raise CanonicalReferenceError("selftest material scratch generation is not byte-clean")


__all__ = [
    "GeneratedSelftestMaterial",
    "generate_selftest_material",
    "verify_selftest_material_replay",
]
