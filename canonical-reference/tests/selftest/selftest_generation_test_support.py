"""Bounded retained-fixture setup for shared selftest generator/reader tests."""

import json
from copy import deepcopy
from functools import cache
from pathlib import Path

from pytest import MonkeyPatch

import kamerton_canonical.runner.selftest.selftest_generation as generation
from kamerton_canonical.runner.current_answers.placement import answer_directory
from kamerton_canonical.runner.protocol.artifact_identity import (
    ArtifactReference,
    GenerationIdentity,
    SuiteManifest,
)
from kamerton_canonical.runner.protocol.consumed_versions import current_consumed_versions
from kamerton_canonical.runner.selftest.selftest_route_material import route_templates
from kamerton_canonical.runner.suite.suite_artifact_writer import SuiteObjectWriter
from kamerton_canonical.runner.suite.suite_authority import GenerationProducer
from kamerton_canonical.runner.suite.suite_records import decode_suite_manifest

_ROOT = Path(__file__).resolve().parents[3]
_STATUS_PATH = "spec/canonical-reference-status.json"


def generation_identity() -> GenerationIdentity:

    return GenerationIdentity(
        consumed_versions=current_consumed_versions(),
        generator_id="canonical_golden_generator_v1",
        canonical_numerics_id="canonical_r32_pinned_numpy_2_5_5_v1",
        input_files=("spec/assets/consumed-versions.json",),
    )


@cache
def _retained_route_fixture() -> tuple[
    list[dict[str, object]], tuple[ArtifactReference, ...], dict[str, bytes]
]:
    """Share immutable retained route data across codec-fault tests, not replay tests."""

    locator = json.loads((_ROOT / _STATUS_PATH).read_bytes())["suite_manifest"]
    suite = decode_suite_manifest(
        (
            answer_directory(_ROOT, "docs/evidence/goldens/v1")
            / locator["path"].removeprefix("docs/evidence/goldens/v1/")
        ).read_bytes(),
        expected_byte_count=locator["byte_count"],
        expected_sha256=locator["sha256"],
    )
    writer = SuiteObjectWriter(generation_identity())
    templates = route_templates(writer, answer_directory(_ROOT, "docs/evidence/goldens/v1"), suite)
    return templates, writer.references(), writer.bundle.snapshot()


def _cached_route_fixture(
    writer: SuiteObjectWriter,
    golden_root: Path,
    suite: SuiteManifest,
) -> list[dict[str, object]]:
    assert golden_root == answer_directory(_ROOT, "docs/evidence/goldens/v1")
    assert suite.cases
    templates, references, image = _retained_route_fixture()
    for reference in references:
        writer.add(
            image[reference.path],
            role=reference.role,
            contract_id=reference.contract_id,
            media_type=reference.media_type,
            input_sha256=reference.provenance.input_sha256,
        )
    return deepcopy(templates)


def generate_selftest_for_test(
    monkeypatch: MonkeyPatch,
    *,
    fresh_routes: bool = False,
) -> generation.GeneratedSelftestMaterial:
    def identity(
        *,
        source_root: Path,
        reference_revision: str | None,
        runtime_attestation_payload: bytes,
        producer: GenerationProducer,
    ) -> GenerationIdentity:
        assert source_root == _ROOT
        assert reference_revision is None
        assert runtime_attestation_payload == b"test runtime"
        assert producer.generator_id == "canonical_golden_generator_v1"
        assert producer.executing_source_root == _ROOT
        return generation_identity()

    monkeypatch.setattr(generation, "build_generation_identity", identity)
    monkeypatch.setattr(
        generation, "route_templates", route_templates if fresh_routes else _cached_route_fixture
    )
    return generation.generate_selftest_material(
        source_root=_ROOT,
        reference_revision=None,
        runtime_attestation_payload=b"test runtime",
    )
