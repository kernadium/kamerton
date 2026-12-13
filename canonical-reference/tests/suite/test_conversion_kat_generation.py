"""Focused exact-vector, replay, CAS, and CLI checks for the conversion KAT."""

import json
import re
from pathlib import Path
from typing import Any, cast

import pytest
import rfc8785
from pytest import CaptureFixture, MonkeyPatch

import kamerton_canonical.runner.suite.conversion_kat_cli as conversion_cli_module
import kamerton_canonical.runner.suite.conversion_kat_generation as generation_module
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.runner.artifacts.content_store import object_path_for_sha256
from kamerton_canonical.runner.protocol.artifact_identity import GenerationIdentity
from kamerton_canonical.runner.protocol.consumed_versions import current_consumed_versions
from kamerton_canonical.runner.suite.conversion_kat_generation import (
    BF16_ROUTE_ID,
    CONVERSION_KAT_ASSET_ID,
    CONVERSION_KAT_CONTRACT,
    CONVERSION_KAT_GENERATOR_ID,
    CONVERSION_KAT_SCHEMA,
    FP32_ROUTE_ID,
    GeneratedConversionKat,
    generate_scalar_conversion_kat,
    verify_conversion_kat_replay,
)
from kamerton_canonical.runner.suite.suite_authority import (
    GenerationProducer,
    generation_identity_payload,
)
from kamerton_canonical.runner.suite.suite_cli import default_source_root

_REVISION = "1" * 40
_FAILURE_EXIT = 2
_BINARY64_EXPONENT = 0x7FF
_BINARY64_EXPONENT_SHIFT = 52
_TWO_RUN_IMAGE_COUNT = 4
_FP64_BITS = re.compile(r"[0-9a-f]{16}\Z", flags=re.ASCII)
_FP32_BITS = re.compile(r"[0-9a-f]{8}\Z", flags=re.ASCII)
_BF16_BITS = re.compile(r"[0-9a-f]{4}\Z", flags=re.ASCII)

_EXPECTED_FP32 = (
    ("positive_zero", "0000000000000000", "00000000"),
    ("negative_zero", "8000000000000000", "80000000"),
    ("below_even_midpoint", "3ff000000fffffff", "3f800000"),
    ("even_midpoint", "3ff0000010000000", "3f800000"),
    ("above_even_midpoint", "3ff0000010000001", "3f800001"),
    ("odd_lower_midpoint", "3ff0000030000000", "3f800002"),
    ("negative_even_midpoint", "bff0000010000000", "bf800000"),
    ("zero_subnormal_midpoint", "3690000000000000", "00000000"),
    ("above_zero_subnormal_midpoint", "3690000000000001", "00000001"),
    ("below_subnormal_normal_midpoint", "380fffffdfffffff", "007fffff"),
    ("subnormal_normal_midpoint", "380fffffe0000000", "00800000"),
    ("above_subnormal_normal_midpoint", "380fffffe0000001", "00800000"),
    ("normal_carry", "3fffffffffffffff", "40000000"),
    ("below_finite_overflow_midpoint", "47efffffefffffff", "7f7fffff"),
    ("finite_overflow_midpoint", "47effffff0000000", "7f800000"),
)

_EXPECTED_BF16 = (
    ("positive_zero", "0000000000000000", "0000"),
    ("negative_zero", "8000000000000000", "8000"),
    ("below_even_midpoint", "3ff00fffffffffff", "3f80"),
    ("even_midpoint", "3ff0100000000000", "3f80"),
    ("above_even_midpoint", "3ff0100000000001", "3f81"),
    ("odd_lower_midpoint", "3ff0300000000000", "3f82"),
    ("negative_even_midpoint", "bff0100000000000", "bf80"),
    ("zero_subnormal_midpoint", "3790000000000000", "0000"),
    ("above_zero_subnormal_midpoint", "3790000000000001", "0001"),
    ("below_subnormal_normal_midpoint", "380fdfffffffffff", "007f"),
    ("subnormal_normal_midpoint", "380fe00000000000", "0080"),
    ("above_subnormal_normal_midpoint", "380fe00000000001", "0080"),
    ("normal_carry", "3fffffffffffffff", "4000"),
    ("finite_overflow_midpoint", "47eff00000000000", "7f80"),
)

_EXPECTED_NEGATIVE_WITNESSES = (
    ("3ff0100008000000", "3f81", "3f80"),
    ("3ff02ffff8000000", "3f81", "3f82"),
    ("3790000800000000", "0001", "0000"),
)


def _identity() -> GenerationIdentity:

    return GenerationIdentity(
        consumed_versions=current_consumed_versions(),
        generator_id=CONVERSION_KAT_GENERATOR_ID,
        canonical_numerics_id="canonical_r32_pinned_numpy_2_5_5_v1",
        input_files=("spec/assets/consumed-versions.json",),
    )


def _generate(monkeypatch: MonkeyPatch) -> GeneratedConversionKat:
    _patch_generation_identity(monkeypatch)
    return generate_scalar_conversion_kat(
        source_root=Path(),
        reference_revision=_REVISION,
        runtime_attestation_payload=b"runtime-attestation",
    )


def _patch_generation_identity(monkeypatch: MonkeyPatch) -> None:
    def build(**arguments: object) -> GenerationIdentity:
        assert arguments["producer"] == GenerationProducer(
            generator_id=CONVERSION_KAT_GENERATOR_ID,
            executing_source_root=Path(generation_module.__file__).resolve().parents[5],
        )
        return _identity()

    monkeypatch.setattr(generation_module, "build_generation_identity", build)


def _asset_document(generated: GeneratedConversionKat) -> tuple[dict[str, object], bytes]:
    payload = generated.snapshot()[generated.asset_reference.path]
    parsed = cast(object, json.loads(payload))
    assert type(parsed) is dict
    return cast(dict[str, object], parsed), payload


def _vector_rows(route: dict[str, object]) -> tuple[tuple[str, str, str], ...]:
    vectors = cast(list[dict[str, str]], route["vectors"])
    return tuple(
        (row["case_id"], row["source_bits"], row["expected_destination_bits"]) for row in vectors
    )


class WhenTheScalarConversionKatIsGenerated:
    def should_emit_one_canonical_content_addressed_object(self, monkeypatch: MonkeyPatch) -> None:
        # Given: the full golden identity for one provisional KAT asset
        generated = _generate(monkeypatch)

        # When: the generator produces its sole content-addressed object
        document, payload = _asset_document(generated)

        # Then: identity, canonical bytes, and one-object closure are exact
        assert frozenset(document) == frozenset(
            {
                "asset_id",
                "contract_id",
                "generation_identity",
                "golden_status",
                "negative_witnesses",
                "routes",
                "schema",
            }
        )
        assert document["asset_id"] == CONVERSION_KAT_ASSET_ID
        assert document["contract_id"] == CONVERSION_KAT_CONTRACT
        assert document["schema"] == CONVERSION_KAT_SCHEMA
        assert document["golden_status"] == "v1"
        assert payload == rfc8785.dumps(cast(Any, document))
        assert not payload.endswith(b"\n")
        assert len(generated.snapshot()) == 1
        assert generated.asset_reference.path == object_path_for_sha256(
            generated.asset_reference.sha256
        )
        assert generated.asset_reference.contract_id == CONVERSION_KAT_CONTRACT
        assert generated.asset_reference.provenance.producer_id == CONVERSION_KAT_GENERATOR_ID
        assert generated.generation_identity.generator_id == CONVERSION_KAT_GENERATOR_ID
        assert document["generation_identity"] == json.loads(
            generation_identity_payload(generated.generation_identity)
        )

    def should_emit_exactly_two_self_identifying_direct_routes(
        self, monkeypatch: MonkeyPatch
    ) -> None:
        # Given: the settled fp64-to-bf16 and fp64-to-fp32 boundary vectors
        generated = _generate(monkeypatch)

        # When: the stable keyed route rows are extracted from the generated object
        document, _payload = _asset_document(generated)
        routes = cast(dict[str, dict[str, object]], document["routes"])

        # Then: the stable RFC 6901 route keys self-identify and no third route exists
        assert tuple(routes) == (BF16_ROUTE_ID, FP32_ROUTE_ID)
        assert frozenset(routes) == frozenset((BF16_ROUTE_ID, FP32_ROUTE_ID))
        for route_id, route in routes.items():
            assert route["route_id"] == route_id
            assert route["source_dtype"] == "fp64"
            assert route["intermediate_dtypes"] == []
            assert route["rounding"] == "round_to_nearest_ties_to_even"
        assert routes[BF16_ROUTE_ID]["destination_dtype"] == "bf16"
        assert routes[FP32_ROUTE_ID]["destination_dtype"] == "fp32"
        assert _vector_rows(routes[BF16_ROUTE_ID]) == _EXPECTED_BF16
        assert _vector_rows(routes[FP32_ROUTE_ID]) == _EXPECTED_FP32

    def should_keep_finite_fixed_width_bits_and_divergent_via_fp32_witnesses(
        self, monkeypatch: MonkeyPatch
    ) -> None:
        # Given: the exact finite route vectors and three midpoint-neighborhood falsifiers
        generated = _generate(monkeypatch)

        # When: route bit fields and the sole negative-witness set are inspected
        document, _payload = _asset_document(generated)
        routes = cast(dict[str, dict[str, object]], document["routes"])
        negative = cast(dict[str, list[dict[str, object]]], document["negative_witnesses"])

        # Then: every bit field is lowercase, prefix-free, fixed-width, and finite-source only
        for route_id, pattern in ((BF16_ROUTE_ID, _BF16_BITS), (FP32_ROUTE_ID, _FP32_BITS)):
            for row in cast(list[dict[str, str]], routes[route_id]["vectors"]):
                assert _FP64_BITS.fullmatch(row["source_bits"]) is not None
                assert pattern.fullmatch(row["expected_destination_bits"]) is not None
                source_exponent = (
                    int(row["source_bits"], 16) >> _BINARY64_EXPONENT_SHIFT
                ) & _BINARY64_EXPONENT
                assert source_exponent != _BINARY64_EXPONENT

        # via-fp32 remains only a three-row falsifier whose outputs all differ
        assert frozenset(negative) == frozenset((BF16_ROUTE_ID,))
        witnesses = negative[BF16_ROUTE_ID]
        observed_witnesses = tuple(
            (
                cast(str, row["source_bits"]),
                cast(str, row["direct_destination_bits"]),
                cast(str, row["via_fp32_destination_bits"]),
            )
            for row in witnesses
        )
        assert observed_witnesses == _EXPECTED_NEGATIVE_WITNESSES
        assert all(
            row["comparison_path"] == ["fp64", "fp32", "bf16"]
            and row["outputs_differ"] is True
            and row["direct_destination_bits"] != row["via_fp32_destination_bits"]
            for row in witnesses
        )

    def should_require_a_byte_clean_second_scratch_image(self, monkeypatch: MonkeyPatch) -> None:
        # Given: two independent images generated from the same identity and inputs
        first = _generate(monkeypatch)
        second = _generate(monkeypatch)

        # When: exact replay is checked before and after one extra content object is added
        verify_conversion_kat_replay(first, second)
        second.bundle.add_object(b"unexpected-object")

        # Then: any image or container-identity drift is refused
        with pytest.raises(CanonicalReferenceError, match="not byte-clean"):
            verify_conversion_kat_replay(first, second)
        with pytest.raises(CanonicalReferenceError, match="exact generated conversion KATs"):
            verify_conversion_kat_replay(first, cast(GeneratedConversionKat, object()))


class WhenTheScalarConversionKatCliRuns:
    def should_generate_two_images_before_publish_and_exact_check(
        self,
        tmp_path: Path,
        monkeypatch: MonkeyPatch,
        capsys: CaptureFixture[str],
    ) -> None:
        # Given: deterministic runtime bytes and a factory retaining each independent image
        generated: list[GeneratedConversionKat] = []
        assert default_source_root() == Path(__file__).resolve().parents[3]
        _patch_generation_identity(monkeypatch)
        monkeypatch.setattr(conversion_cli_module, "capture_runtime_attestation", object)
        monkeypatch.setattr(
            conversion_cli_module,
            "encode_runtime_attestation",
            lambda _: b"runtime-attestation",
        )

        def generate(
            *,
            source_root: Path,
            reference_revision: str | None,
            runtime_attestation_payload: bytes,
        ) -> GeneratedConversionKat:
            result = generate_scalar_conversion_kat(
                source_root=source_root,
                reference_revision=reference_revision,
                runtime_attestation_payload=runtime_attestation_payload,
            )
            generated.append(result)
            return result

        monkeypatch.setattr(conversion_cli_module, "generate_scalar_conversion_kat", generate)
        output = tmp_path / "conversion-kat"
        arguments = [
            "--output",
            str(output),
            "--source-root",
            str(tmp_path),
            "--reference-revision",
            _REVISION,
        ]

        # When: publication and then exact closure checking each execute
        published = conversion_cli_module.run(arguments)
        publish_output = capsys.readouterr()
        checked = conversion_cli_module.run([*arguments, "--check"])
        check_output = capsys.readouterr()

        # Then: each action used two distinct images and reported the immutable locator
        assert published == checked == 0
        assert len(generated) == _TWO_RUN_IMAGE_COUNT
        assert len({id(item.bundle) for item in generated}) == _TWO_RUN_IMAGE_COUNT
        assert publish_output.err == check_output.err == ""
        assert publish_output.out == check_output.out
        assert publish_output.out.startswith("scalar_conversion_kat path=objects/sha256/")
        generated[0].bundle.check(output)

    def should_refuse_replay_drift_before_publishing(
        self,
        tmp_path: Path,
        monkeypatch: MonkeyPatch,
        capsys: CaptureFixture[str],
    ) -> None:
        # Given: two generated images whose replay contains one unexpected object
        first = _generate(monkeypatch)
        replay = _generate(monkeypatch)
        replay.bundle.add_object(b"drift")
        images = iter((first, replay))
        monkeypatch.setattr(conversion_cli_module, "capture_runtime_attestation", object)
        monkeypatch.setattr(
            conversion_cli_module,
            "encode_runtime_attestation",
            lambda _: b"runtime-attestation",
        )
        monkeypatch.setattr(
            conversion_cli_module,
            "generate_scalar_conversion_kat",
            lambda **_: next(images),
        )
        output = tmp_path / "must-not-exist"

        # When: the CLI reaches the mandatory pre-publication replay comparison
        result = conversion_cli_module.run(
            ["--output", str(output), "--reference-revision", _REVISION]
        )

        # Then: it reports the failed replay and publishes no partial object image
        captured = capsys.readouterr()
        assert result == _FAILURE_EXIT
        assert "not byte-clean" in captured.err
        assert captured.out == ""
        assert not output.exists()


@pytest.mark.parametrize(
    "operation,message",
    [
        pytest.param("width", "fixed-width field", id="overflowed-word-field"),
        pytest.param("dtype", "dtype is not admitted", id="unregistered-destination"),
        pytest.param("witness", "does not distinguish", id="nondiscriminating-witness"),
    ],
)
def test_should_refuse_kat_construction_when_a_vector_or_witness_is_invalid(
    operation: str, message: str
) -> None:
    # Given: the exact finite 1.0 word, which has no direct-versus-double-rounding discrepancy.
    specification = generation_module._VectorSpec(case_id="probe", source_bits=0x3FF0000000000000)
    # When: the selected vector or witness constructor receives that invalid input.
    # Then: oversized fields, unsupported routes and useless falsifiers are rejected.
    with pytest.raises(CanonicalReferenceError, match=message):
        if operation == "width":
            generation_module._fixed_width_bits(0x10000, 4)
        elif operation == "dtype":
            generation_module._vector_document(specification, "fp64")
        else:
            generation_module._negative_witness_document(specification)


@pytest.mark.parametrize(
    "payload,message",
    [
        pytest.param(b"not-json", "not strict JSON", id="malformed-identity-json"),
        pytest.param(b"[]", "not one JSON object", id="identity-array"),
    ],
)
def test_should_translate_identity_refusal_when_generation_payload_json_is_invalid(
    monkeypatch: MonkeyPatch, payload: bytes, message: str
) -> None:
    # Given: the identity codec seam returns malformed JSON or a non-object JSON value.
    monkeypatch.setattr(generation_module, "generation_identity_payload", lambda _: payload)
    # When: the generation document parser reads the codec output.
    # Then: no malformed identity reaches canonical KAT publication.
    with pytest.raises(CanonicalReferenceError, match=message):
        generation_module._generation_document(_identity())
