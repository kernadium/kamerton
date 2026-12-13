"""Shared selftest materialization reuses the existing generator and retained answers."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest
from pytest import CaptureFixture, MonkeyPatch

import kamerton_canonical.runner.selftest.selftest_common_material as common
import kamerton_canonical.runner.selftest.selftest_generation as generation
import kamerton_canonical.runner.suite.suite_cli as cli
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.runner.artifacts.content_store import (
    check_bundle,
    object_path_for_sha256,
    publish_bundle,
)
from kamerton_canonical.runner.protocol.artifact_identity import CaseManifest
from kamerton_canonical.runner.protocol.initialization_record import (
    InitializationRecord,
    decode_initialization_record,
)
from kamerton_canonical.runner.suite.suite_artifact_writer import SuiteObjectWriter
from kamerton_canonical.runner.suite.suite_authority import GenerationProducer
from kamerton_canonical.runner.suite.suite_records import decode_case_manifest
from tests.selftest.selftest_generation_test_support import generate_selftest_for_test

_ROOT = Path(__file__).resolve().parents[3]
_STATUS_PATH = "spec/canonical-reference-status.json"
_COMMON_COUNT = 4
_ROUTE_SOURCE_COUNT = 8
# SCEN-001's selected case2a has three model blocks in both numeric modes.
_CASE2A_BLOCK_COUNT = 3


class WhenSelftestMaterialIsGenerated:
    def should_propagate_generation_input_refusal_before_fixture_materialization(
        self,
        monkeypatch: MonkeyPatch,
    ) -> None:
        # Given: the current identity boundary refuses its required committed locator input.
        def refuse(*, source_root: Path, producer: GenerationProducer, **_: object) -> None:
            assert source_root == _ROOT and _STATUS_PATH in producer.input_files
            raise CanonicalReferenceError("fixture locator differs from committed source")

        monkeypatch.setattr(generation, "build_generation_identity", refuse)

        # When: generation authenticates the current suite locator before using retained answers
        # Then: source-authentication failure remains the CLI's owned generation refusal
        with pytest.raises(
            CanonicalReferenceError, match=r"^fixture locator differs from committed source$"
        ):
            generation.generate_selftest_material(
                source_root=_ROOT,
                reference_revision=None,
                runtime_attestation_payload=b"test runtime",
            )

    def should_materialize_real_common_answers_with_explicit_external_route_sources(
        self,
        monkeypatch: MonkeyPatch,
    ) -> None:
        # Given: retained source manifests and the existing generator identity boundary
        generated = generate_selftest_for_test(monkeypatch)

        # When: a separate shared fixture inventory is assembled without executing graph math
        image = generated.bundle.snapshot()
        manifest = json.loads(image[generated.manifest_reference.path])
        rows = {row["fixture_id"]: row for row in manifest["common_rows"]}

        # Then: four complete common rows resolve, with route sources not miscounted as rows
        assert manifest["artifact_set_kind"] == "selftest_fixture_inventory"
        assert len(rows) == _COMMON_COUNT
        assert len(manifest["route_sources"]) == _ROUTE_SOURCE_COUNT
        assert list(rows) == sorted(rows)
        assert rows["initialization_kat"]["comparison"] == {
            "kind": "exact_bytes",
            "expected_sha256": "33a4695b8b36d1f876c782232ae75c87e19ea02330282ccf6c7586d47a8c74d7",
        }
        for row in rows.values():
            assert object_path_for_sha256(row["input_sha256"]) in image
            expected = row["comparison"]["expected_sha256"]
            assert hashlib.sha256(image[object_path_for_sha256(expected)]).hexdigest() == expected
        initialization = json.loads(
            image[object_path_for_sha256(rows["initialization_kat"]["input_sha256"])]
        )
        assert (
            image[initialization["initialization_input"]["path"]]
            == b'{"parameter_seed":"0x0000000000000123"}'
        )
        # SCEN-001 selects three blocks for 2a in both modes.
        cases = [
            decode_case_manifest(
                image[reference["path"]],
                expected_byte_count=int(reference["byte_count"]),
                expected_sha256=reference["sha256"],
            )
            for reference in initialization["source_case_manifests"]
        ]
        assert [(case.roster_id, case.numeric_mode) for case in cases] == [
            ("2a", "bf16"),
            ("2a", "fp32"),
        ]
        configuration = json.loads(image[initialization["configuration"]["path"]])
        assert configuration["model_configuration"]["block_count"] == _CASE2A_BLOCK_COUNT

    @pytest.mark.parametrize(
        ("fault", "message"),
        [
            ("case", "selftest initialization source must be the retained 2a case"),
            ("roster", "selftest initialization source must be the retained 2a case"),
            ("parameter-digest", "selftest initialization answers differ across numeric modes"),
            ("parameter-size", "selftest initialization answers differ across numeric modes"),
            ("record-digest", "selftest initialization answers differ across numeric modes"),
        ],
        ids=("case", "roster", "parameter-digest", "parameter-size", "record-digest"),
    )
    def should_refuse_wrong_variant_or_disagreement_between_authenticated_case_projections(
        self,
        monkeypatch: MonkeyPatch,
        fault: str,
        message: str,
    ) -> None:
        # Given: the real retained decoder, with one injected typed projection disagreement
        decode = decode_case_manifest

        def changed(
            payload: bytes, *, expected_byte_count: int, expected_sha256: str
        ) -> CaseManifest:
            case = decode(
                payload, expected_byte_count=expected_byte_count, expected_sha256=expected_sha256
            )
            if fault == "case":
                return replace(case, case_id="another_case")
            if fault == "roster":
                return replace(case, roster_id="2b")
            if case.numeric_mode != "fp32":
                return case
            role = "initialization_record" if fault == "record-digest" else "initial_parameters"
            return replace(
                case,
                artifacts=tuple(
                    (
                        replace(artifact, byte_count="1")
                        if fault == "parameter-size"
                        else replace(artifact, sha256="0" * 64)
                    )
                    if artifact.role == role
                    else artifact
                    for artifact in case.artifacts
                ),
            )

        monkeypatch.setattr(common, "decode_case_manifest", changed)

        # When: common fixture assembly joins the two independently authenticated mode sources
        # Then: neither a wrong variant nor inconsistent retained answers produce a roster row
        with pytest.raises(CanonicalReferenceError, match=f"^{message}$"):
            generate_selftest_for_test(monkeypatch)

    def should_refuse_an_absent_cross_mode_initialization_inventory(
        self, monkeypatch: MonkeyPatch
    ) -> None:
        # Given: a valid generator identity but no retained numeric-mode case pair
        writer = SuiteObjectWriter(generate_selftest_for_test(monkeypatch).generation_identity)

        # When: initialization materialization is asked to omit its independent mode equality join
        # Then: a missing mode source does not become an implicit common-answer assertion
        with pytest.raises(
            CanonicalReferenceError,
            match=r"^selftest initialization needs both retained numeric modes$",
        ):
            common.initialization_row(writer, _ROOT, ())

    @pytest.mark.parametrize("fault", ["digest", "size"], ids=("digest", "size"))
    def should_refuse_record_to_parameter_identity_disagreement(
        self,
        monkeypatch: MonkeyPatch,
        fault: str,
    ) -> None:
        # Given: an authenticated record with one injected parameter-reference projection defect
        def changed(
            payload: bytes,
            *,
            expected_byte_count: int,
            expected_sha256: str,
        ) -> InitializationRecord:
            record = decode_initialization_record(
                payload,
                expected_byte_count=expected_byte_count,
                expected_sha256=expected_sha256,
            )
            reference = (
                replace(record.parameter_tensorpack, sha256="0" * 64)
                if fault == "digest"
                else replace(record.parameter_tensorpack, byte_count="1")
            )
            return replace(record, parameter_tensorpack=reference)

        monkeypatch.setattr(common, "decode_initialization_record", changed)

        # When: the common initialization row joins the record to the retained expected pack
        # Then: no copied expected digest conceals an inconsistent initialization lineage
        with pytest.raises(
            CanonicalReferenceError,
            match=r"^selftest initialization record disagrees with retained parameters$",
        ):
            generate_selftest_for_test(monkeypatch)

    def should_replay_the_separate_complete_object_image_byte_for_byte(
        self,
        monkeypatch: MonkeyPatch,
    ) -> None:
        # Given: two independent passes over the same authenticated retained sources
        generated = generate_selftest_for_test(monkeypatch, fresh_routes=True)
        replay = generate_selftest_for_test(monkeypatch, fresh_routes=True)

        # When: the existing generation workflow requests its byte-clean replay check
        generation.verify_selftest_material_replay(generated, replay)

        # Then: every object, reference and emission identity agrees
        assert generated.bundle.snapshot() == replay.bundle.snapshot()
        assert generated.manifest_reference == replay.manifest_reference
        assert generated.emission_order == replay.emission_order

    @pytest.mark.parametrize(
        "fault", ["objects", "manifest", "order"], ids=("objects", "manifest", "order")
    )
    def should_refuse_any_replay_image_or_identity_difference(
        self,
        monkeypatch: MonkeyPatch,
        fault: str,
    ) -> None:
        # Given: two identical generation passes with exactly one replay component changed
        generated = generate_selftest_for_test(monkeypatch)
        replay = generate_selftest_for_test(monkeypatch)
        if fault == "objects":
            replay.bundle.add_object(b"extra object")
        elif fault == "manifest":
            replay = replace(
                replay, manifest_reference=replace(replay.manifest_reference, role="different")
            )
        else:
            replay = replace(replay, emission_order=tuple(reversed(replay.emission_order)))

        # When: complete-image replay is checked before publication
        # Then: no altered image can reach the create-once publication boundary
        with pytest.raises(
            CanonicalReferenceError,
            match=r"^selftest material scratch generation is not byte-clean$",
        ):
            generation.verify_selftest_material_replay(generated, replay)

    @pytest.mark.parametrize("check", [False, True], ids=["publish", "check"])
    def should_use_the_existing_cli_without_calling_golden_execution(
        self,
        monkeypatch: MonkeyPatch,
        tmp_path: Path,
        capsys: CaptureFixture[str],
        check: bool,
    ) -> None:
        # Given: a separately generated fixture image and a forbidden golden execution seam
        generated = generate_selftest_for_test(monkeypatch)

        def material(**_: object) -> generation.GeneratedSelftestMaterial:
            return generated

        def forbidden(**_: object) -> None:
            pytest.fail("selftest materialization must not regenerate the golden suite")

        monkeypatch.setattr(cli, "generate_selftest_material", material)
        monkeypatch.setattr(cli, "generate_authenticated_suite", forbidden)
        monkeypatch.setattr(cli, "capture_runtime_attestation", lambda: None)
        monkeypatch.setattr(cli, "encode_runtime_attestation", lambda _: b"test runtime")
        output = tmp_path / "selftest"
        if check:
            publish_bundle(
                output, generated.files(), manifest_alias=generated.manifest_reference.path
            )
        arguments = ["--selftest-material", "--output", str(output), "--source-root", str(_ROOT)]
        if check:
            arguments.append("--check")

        # When: the existing generator command materializes or verifies the separate object set
        observed = cli.run(arguments)

        # Then: publication/check succeeds and exposes the exact content-addressed entry point
        assert observed == 0
        check_bundle(output, generated.files(), manifest_alias=generated.manifest_reference.path)
        assert capsys.readouterr().out == (
            f"selftest_fixture_manifest path={generated.manifest_reference.path} "
            f"byte_count={generated.manifest_reference.byte_count} "
            f"sha256={generated.manifest_reference.sha256}\n"
        )
