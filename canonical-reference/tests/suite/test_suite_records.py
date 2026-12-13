"""Focused identity, round-trip, and corruption checks for provisional suite manifests."""

from collections.abc import Callable
from dataclasses import replace
from typing import cast

import pytest

from kamerton_canonical.data_type import NumericMode
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.runner.protocol.artifact_identity import (
    CASE_MANIFEST_CONTRACT,
    MANDATORY_ROSTER,
    ArtifactProvenance,
    ArtifactReference,
    CaseManifest,
    GenerationIdentity,
    GoldenStatus,
    SuiteCaseReference,
    SuiteDiagnosticReference,
    SuiteManifest,
)
from kamerton_canonical.runner.protocol.consumed_versions import current_consumed_versions
from kamerton_canonical.runner.suite.suite_records import (
    decode_case_manifest,
    decode_suite_manifest,
    encode_case_manifest,
    encode_suite_manifest,
    manifest_sha256,
)

_SHA_A = "a" * 64
_SHA_B = "b" * 64
_SHA_C = "c" * 64


def _generation_identity() -> GenerationIdentity:

    return GenerationIdentity(
        consumed_versions=current_consumed_versions(),
        generator_id="canonical_golden_generator_v1",
        canonical_numerics_id="canonical_r32_pinned_numpy_2_5_5_v1",
        input_files=("spec/assets/consumed-versions.json",),
    )


def _provenance() -> ArtifactProvenance:
    return ArtifactProvenance(
        producer_id="canonical_golden_generator_v1",
        input_sha256=(_SHA_A,),
        input_files=("spec/assets/consumed-versions.json",),
    )


def _artifact(
    role: str,
    path: str,
    *,
    contract_id: str = "kamerton:tensorpack:1.0",
    digest: str = _SHA_A,
) -> ArtifactReference:
    return ArtifactReference(
        role=role,
        path=path,
        contract_id=contract_id,
        media_type="application/vnd.kamerton.tensorpack.v1",
        byte_count="17",
        sha256=digest,
        provenance=_provenance(),
    )


def _replace_artifact_text_field(
    artifact: ArtifactReference, field: str, value: str
) -> ArtifactReference:
    match field:
        case "path":
            return replace(artifact, path=value)
        case "byte_count":
            return replace(artifact, byte_count=value)
        case "media_type":
            return replace(artifact, media_type=value)
        case "sha256":
            return replace(artifact, sha256=value)
        case _:
            raise AssertionError("test selected an unsupported artifact text field")


def _case(mode: NumericMode = "bf16") -> CaseManifest:
    return CaseManifest(
        roster_id="1a",
        case_id="case1_benign_graph_v1",
        variant_id="benign_mse_output_bias",
        numeric_mode=mode,
        artifact_set_kind=("mandatory_conformance" if mode == "bf16" else "diagnostic_reference"),
        golden_status="v1",
        generation_identity=_generation_identity(),
        artifacts=(
            _artifact("config", "objects/aa/config.json", contract_id="kamerton:configuration:1.0"),
            _artifact("input", "objects/bb/input.tensorpack", digest=_SHA_B),
        ),
        comparison_sites=("blocks.00000000.next_residual_stream", "prediction"),
    )


def _goldenless_case() -> CaseManifest:
    return CaseManifest(
        roster_id="4",
        case_id="measured_blas_dispatch_hedge_v1",
        variant_id="measured_blas_dispatch_hedge_v1",
        numeric_mode="bf16",
        artifact_set_kind="goldenless_scale_diagnostic",
        golden_status="absent",
        generation_identity=_generation_identity(),
        artifacts=(
            _artifact(
                "config",
                "objects/cc/hedge-config.json",
                contract_id="kamerton:configuration:1.0",
            ),
            _artifact("input", "objects/dd/hedge-input.tensorpack", digest=_SHA_C),
        ),
        comparison_sites=("input_gradient", "logits", "loss"),
    )


def _suite() -> SuiteManifest:
    cases: list[SuiteCaseReference] = []
    outputs: list[ArtifactReference] = []
    numeric_modes: tuple[NumericMode, ...] = ("bf16", "fp32")
    for roster_number, roster_id in enumerate(MANDATORY_ROSTER):
        for mode_number, mode in enumerate(numeric_modes):
            digest = f"{roster_number * 2 + mode_number + 32:064x}"
            manifest = _artifact(
                "case_manifest",
                f"cases/{roster_id}/{mode}/manifest.json",
                contract_id=CASE_MANIFEST_CONTRACT,
                digest=digest,
            )
            cases.append(
                SuiteCaseReference(roster_id=roster_id, numeric_mode=mode, manifest=manifest)
            )
            outputs.append(manifest)
    diagnostic_manifest = _artifact(
        "case_manifest",
        "cases/4/bf16/manifest.json",
        contract_id=CASE_MANIFEST_CONTRACT,
        digest=f"{64:064x}",
    )
    outputs.append(diagnostic_manifest)
    return SuiteManifest(
        suite_id="mandatory_v1",
        golden_status="v1",
        generation_identity=_generation_identity(),
        cases=tuple(cases),
        diagnostics=(SuiteDiagnosticReference(roster_id="4", manifest=diagnostic_manifest),),
        outputs=tuple(sorted(outputs, key=lambda item: item.path.encode("utf-8"))),
    )


def _decode_case(payload: bytes) -> CaseManifest:
    return decode_case_manifest(
        payload,
        expected_byte_count=len(payload),
        expected_sha256=manifest_sha256(payload),
    )


def _decode_suite(payload: bytes) -> SuiteManifest:
    return decode_suite_manifest(
        payload,
        expected_byte_count=len(payload),
        expected_sha256=manifest_sha256(payload),
    )


class WhenManifestRecordsRoundTrip:
    def should_preserve_case_and_suite_identity_when_authenticated(self) -> None:
        # Given: one case and the exact six-by-two suite plus goldenless census
        case = _case()
        goldenless_case = _goldenless_case()
        suite = _suite()

        # When: both records cross their authenticated canonical JSON boundary
        case_payload = encode_case_manifest(case)
        goldenless_payload = encode_case_manifest(goldenless_case)
        suite_payload = encode_suite_manifest(suite)

        # Then: typed values and re-encoded bytes remain exact
        decoded_case = _decode_case(case_payload)
        decoded_goldenless = _decode_case(goldenless_payload)
        decoded_suite = _decode_suite(suite_payload)
        assert decoded_case == case
        assert decoded_goldenless == goldenless_case
        assert decoded_suite == suite
        assert encode_case_manifest(decoded_case) == case_payload
        assert encode_case_manifest(decoded_goldenless) == goldenless_payload
        assert encode_suite_manifest(decoded_suite) == suite_payload

    def should_bind_mode_to_mandatory_or_diagnostic_kind_when_constructed(self) -> None:
        # Given: the same logical fixture in the two SCEN-001 generated modes
        bf16_case = _case("bf16")
        fp32_case = _case("fp32")

        # When: their artifact-set kinds are observed
        # Then: only bf16 is mandatory and fp32 remains diagnostic
        assert bf16_case.artifact_set_kind == "mandatory_conformance"
        assert fp32_case.artifact_set_kind == "diagnostic_reference"

    def should_keep_the_goldenless_hedge_counted_without_conformance_credit(self) -> None:
        # Given: the SCEN-001 case-four manifest and complete suite census
        case = _goldenless_case()
        suite = _suite()

        # When: their status and census placement are observed
        # Then: bf16 work is planned but no golden or conformance row is fabricated
        assert case.numeric_mode == "bf16"
        assert case.artifact_set_kind == "goldenless_scale_diagnostic"
        assert case.golden_status == "absent"
        assert tuple(item.roster_id for item in suite.diagnostics) == ("4",)
        assert all(item.roster_id != "4" for item in suite.cases)


class WhenManifestIdentityIsInvalid:
    @pytest.mark.parametrize(
        ("field", "value", "message"),
        (
            pytest.param("path", "../escape", "traversal", id="path-traversal"),
            pytest.param("byte_count", "017", "canonical decimal", id="leading-zero-count"),
            pytest.param("media_type", "Application/JSON", "media_type", id="media-type"),
            pytest.param("sha256", "A" * 64, "SHA-256", id="uppercase-digest"),
        ),
    )
    def should_refuse_noncanonical_artifact_identity_when_constructed(
        self, field: str, value: str, message: str
    ) -> None:
        # Given: one otherwise complete artifact reference
        artifact = _artifact("input", "objects/input.tensorpack")

        # When: the malformed identity is constructed
        # Then: it refuses before any manifest can authenticate it
        with pytest.raises(CanonicalReferenceError, match=message):
            _replace_artifact_text_field(artifact, field, value)

    def should_refuse_incomplete_generation_inputs_when_constructed(self) -> None:
        # Given: a generation identity with its required semantic input-file note omitted
        identity = _generation_identity()

        # When: the incomplete current identity is constructed
        # Then: current generation cannot silently omit its required input declaration
        with pytest.raises(CanonicalReferenceError, match="nonempty string tuple"):
            replace(identity, input_files=())

    def should_refuse_duplicate_case_roles_or_comparisons_when_constructed(self) -> None:
        # Given: a case with duplicate artifact roles or duplicate comparison sites
        case = _case()
        duplicate_artifact = replace(case.artifacts[1], path="objects/cc/other.tensorpack")

        # When: either ambiguous inventory is constructed
        # Then: a consumer never chooses one duplicate by accident
        with pytest.raises(CanonicalReferenceError, match="artifact roles"):
            replace(case, artifacts=(*case.artifacts, duplicate_artifact))
        with pytest.raises(CanonicalReferenceError, match="comparison_sites"):
            replace(case, comparison_sites=("prediction", "prediction"))

    def should_refuse_wrong_mode_kind_or_nonprovisional_status_when_constructed(self) -> None:
        # Given: one valid mandatory bf16 case
        case = _case()

        # When: its mode semantics or golden status are relabeled
        # Then: neither diagnostic promotion nor premature freeze is representable
        with pytest.raises(CanonicalReferenceError, match="artifact_set_kind"):
            replace(case, artifact_set_kind="diagnostic_reference")
        with pytest.raises(CanonicalReferenceError, match="v1"):
            replace(case, golden_status=cast(GoldenStatus, "frozen_v1"))

    def should_refuse_golden_or_wrong_mode_when_case_four_is_goldenless(self) -> None:
        # Given: the exact goldenless dispatch hedge
        case = _goldenless_case()

        # When: it is relabeled as a golden, another mode, or a conformance kind
        # Then: the controlled non-golden boundary refuses every promotion
        with pytest.raises(CanonicalReferenceError, match="goldenless diagnostic"):
            replace(case, golden_status="v1")
        with pytest.raises(CanonicalReferenceError, match="goldenless diagnostic"):
            replace(case, numeric_mode="fp32")
        with pytest.raises(CanonicalReferenceError, match="goldenless diagnostic"):
            replace(case, artifact_set_kind="mandatory_conformance")


class WhenSuiteClosureIsInvalid:
    def should_refuse_missing_or_reordered_mode_rows_when_constructed(self) -> None:
        # Given: the exact twelve-row suite
        suite = _suite()

        # When: a row is absent or the first two modes are reversed
        # Then: the finite SCEN-001 denominator refuses
        with pytest.raises(CanonicalReferenceError, match="six-by-two"):
            replace(suite, cases=suite.cases[:-1])
        with pytest.raises(CanonicalReferenceError, match="six-by-two"):
            replace(suite, cases=(suite.cases[1], suite.cases[0], *suite.cases[2:]))

    def should_refuse_an_output_closure_missing_a_case_manifest_when_constructed(self) -> None:
        # Given: a suite whose first case manifest is no longer in its complete output list
        suite = _suite()

        # When: the incomplete closure is constructed
        # Then: the suite rejects the missing generated output
        with pytest.raises(CanonicalReferenceError, match="omits a case manifest"):
            replace(
                suite,
                outputs=tuple(
                    output
                    for output in suite.outputs
                    if output.sha256 != suite.cases[0].manifest.sha256
                ),
            )

    def should_refuse_a_missing_or_uncounted_goldenless_diagnostic(self) -> None:
        # Given: the exact twelve conformance/reference rows and one counted hedge
        suite = _suite()

        # When: the census row or its output is removed
        # Then: case four cannot silently disappear merely because it is goldenless
        with pytest.raises(CanonicalReferenceError, match="goldenless census"):
            replace(suite, diagnostics=())
        with pytest.raises(CanonicalReferenceError, match="omits a diagnostic manifest"):
            replace(
                suite,
                outputs=tuple(
                    output
                    for output in suite.outputs
                    if output.sha256 != suite.diagnostics[0].manifest.sha256
                ),
            )


class WhenManifestBytesAreCorrupt:
    def should_refuse_external_identity_mismatch_before_json_parsing(self) -> None:
        # Given: one valid case payload
        payload = encode_case_manifest(_case())

        # When: either external identity differs
        # Then: decoding refuses before trusting its content
        with pytest.raises(CanonicalReferenceError, match="external byte identity"):
            decode_case_manifest(
                payload,
                expected_byte_count=len(payload) + 1,
                expected_sha256=manifest_sha256(payload),
            )
        with pytest.raises(CanonicalReferenceError, match="external byte identity"):
            decode_case_manifest(
                payload,
                expected_byte_count=len(payload),
                expected_sha256=_SHA_C,
            )

    @pytest.mark.parametrize(
        ("mutate", "message"),
        (
            pytest.param(
                lambda value: value.replace(
                    b'"contract_id":"kamerton:case_manifest:1.0"',
                    b'"contract_id":"kamerton:case_manifest:1.1"',
                ),
                "unsupported",
                id="adjacent-version",
            ),
            pytest.param(lambda value: value + b"\n", "canonical", id="trailing-newline"),
            pytest.param(lambda value: b"\xef\xbb\xbf" + value, "BOM", id="bom"),
        ),
    )
    def should_refuse_version_or_encoding_mutation_when_authenticated(
        self, mutate: object, message: str
    ) -> None:
        # Given: a mutation of one valid case payload
        payload = cast(Callable[[bytes], bytes], mutate)(encode_case_manifest(_case()))

        # When: the mutation is authenticated under its own external identity
        # Then: strict version/encoding dispatch still refuses it
        with pytest.raises(CanonicalReferenceError, match=message):
            _decode_case(payload)

    def should_refuse_unknown_fields_and_duplicate_keys_when_authenticated(self) -> None:
        # Given: independently authenticated JSON with an unknown or duplicate root field
        payload = encode_case_manifest(_case())
        unknown = payload.replace(b'"variant_id"', b'"unknown":0,"variant_id"')
        duplicate = payload[:-1] + b',"case_id":"duplicate"}'

        # When: each document crosses the reader boundary
        # Then: closed fields and duplicate-key rejection both fire
        with pytest.raises(CanonicalReferenceError, match="unknown"):
            _decode_case(unknown)
        with pytest.raises(CanonicalReferenceError, match="duplicate"):
            _decode_case(duplicate)
