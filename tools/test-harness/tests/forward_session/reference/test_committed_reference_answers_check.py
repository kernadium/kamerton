"""Verification tests for committed forward reference-answer identity, integrity, and guidance."""

from __future__ import annotations

import copy
import shutil
from pathlib import Path

import numpy as np
import pytest
from kamerton_benchmark.forward_session.distinct_examples import DISTINCT_EXAMPLE_COUNT
from kamerton_benchmark.forward_session.reference import committed_answers
from kamerton_benchmark.forward_session.reference.answer_files import (
    CROSS_CHECK_PRODUCER,
    cross_check_defect,
    matched_cross_check,
)
from kamerton_benchmark.forward_session.reference.committed_answers import (
    audit_committed_reference_answers,
)
from kamerton_benchmark.forward_session.reference.plan_coverage import (
    RULE_DIRECTORY,
    RULE_DUPLICATE,
    RULE_FOLDER_DIGEST,
    RULE_FORMAT,
    RULE_IDENTITY,
    RULE_MISSING,
    RULE_PLAN_INVALID,
    finding_guidance,
)
from kamerton_benchmark.forward_session.reference.source import (
    CANONICAL_PACKAGE,
    reference_source_at,
)
from kamerton_benchmark.forward_session.reference_answer import (
    ANSWER_FILE,
    ANSWER_SCHEMA,
    COMMITTED_ANSWER_DIRECTORY,
    NUMERICS_DECISION,
    OUTPUT_NAME,
    answer_file,
    answer_folder,
    load_reference_answer,
)
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    load_json,
    require_object,
)
from kamerton_benchmark.preview.preview_routes import PLANS_DIRECTORY
from kamerton_benchmark.training_timing.training_profiles import PROFILE_DIRECTORY
from kamerton_canonical.data_type.bfloat16 import bfloat16_bits_from_float64
from kamerton_canonical.tensorpack import TensorDType, TensorRecord, encode_tensorpack
from kamerton_quality.checker_controls.reference_answer_mutations import (
    AnswerFixtureOptions,
    stage_clean_fixture,
    stage_reference_source_fixture,
    write_committed_answer_fixture,
)

SOURCE_ROOT = Path(__file__).resolve().parents[5]
PLAN_PATH = PLANS_DIRECTORY / "cpp-hip-forward-session.json"
NETWORK_1_PROFILE = PROFILE_DIRECTORY / "network-1-batch1.json"
NETWORK_2_PROFILE = PROFILE_DIRECTORY / "network-2-batch1.json"
NETWORK_PROFILES = (NETWORK_1_PROFILE, NETWORK_2_PROFILE)
NETWORK_1_SHA, NETWORK_2_SHA = f"{1:064x}", f"{2:064x}"


def build_clean_repository(root: Path) -> dict[str, Path]:
    (root / ".git").mkdir(parents=True, exist_ok=True)
    folders = stage_clean_fixture(SOURCE_ROOT, root, (PLAN_PATH, NETWORK_PROFILES))
    return dict(zip(("network_1", "network_2"), folders, strict=True))


def _plant_identity_mutation(root: Path, mutation: str) -> Path:
    raw_model = copy.deepcopy(
        require_object(load_json(root / NETWORK_1_PROFILE, "profile")["model_configuration"], "m")
    )
    raw_model["block_count"] = 2
    oversized_model: JsonObject = {
        **raw_model,
        "input_width": 4,
        "model_width": 2_000_000_000,
        "intermediate_width": 626_151_700,
        "block_count": 1,
        "output_width": 427_387_903,
        "output_bias": True,
    }
    bad_weights: JsonObject = {"byte_count": 1024, "sha256": "7" * 64}
    bad_profile: JsonObject = {"canonical_numerics_id": "altered_v0", "controls": {}}
    overrides: dict[str, tuple[JsonObject, JsonObject]] = {
        "reference_profile": ({"reference_profile": bad_profile}, {}),
        "initialization_input": (
            {"initialization_input": {"byte_count": 39, "sha256": "9" * 64}},
            {},
        ),
        "examples": ({"examples": {"byte_count": 32256, "sha256": "8" * 64}}, {}),
        "example_count": ({"example_count": 128}, {}),
        "weights": ({"weights": bad_weights}, {"parameters": bad_weights}),
        "model_configuration": ({"model_configuration": raw_model}, {}),
        "oversized_model": ({"model_configuration": oversized_model}, {}),
        "parameters": ({}, {"parameters": {"byte_count": 64, "sha256": "6" * 64}}),
        "extra_field": ({"unexpected_extra": True}, {}),
        "unsupported_schema": ({"schema": ANSWER_SCHEMA}, {}),
        "missing_field": ({}, {}),
    }
    identity_over, doc_over = overrides[mutation]
    planted = write_committed_answer_fixture(
        root,
        NETWORK_1_PROFILE,
        AnswerFixtureOptions(
            NETWORK_1_SHA,
            identity_overrides=identity_over or None,
            document_overrides=doc_over or None,
        ),
    )
    if mutation != "missing_field":
        return planted
    document = load_json(planted / ANSWER_FILE, "answer")
    identity = require_object(document["identity"], "identity")
    identity.pop("examples")
    renamed_folder = root / COMMITTED_ANSWER_DIRECTORY / answer_folder(identity).name
    planted.rename(renamed_folder)
    (renamed_folder / ANSWER_FILE).write_bytes(canonical_json_bytes(document))
    return renamed_folder


def _plant_symlink_defect(root: Path, target: Path, defect: str) -> None:
    if defect == "symlink-answer-json":
        real_copy = target / "real-answer.json"
        (target / ANSWER_FILE).rename(real_copy)
        (target / ANSWER_FILE).symlink_to(real_copy)
    elif defect == "symlink-extra-entry":
        (target / "link.txt").symlink_to(target / ANSWER_FILE)
    elif defect == "symlink-answer-dir":
        moved = root / "external-answer"
        target.rename(moved)
        target.symlink_to(moved, target_is_directory=True)
    elif defect == "symlink-answers-root":
        answers = root / COMMITTED_ANSWER_DIRECTORY
        moved = root / "external-answers"
        answers.rename(moved)
        answers.symlink_to(moved, target_is_directory=True)
    else:
        benchmarks = root / "benchmarks"
        moved = root / "external-benchmarks"
        benchmarks.rename(moved)
        benchmarks.symlink_to(moved, target_is_directory=True)


def _plant_structural_defect(root: Path, target: Path, defect: str) -> None:
    if defect.startswith("symlink-"):
        _plant_symlink_defect(root, target, defect)
    elif defect == "malformed-json":
        (target / ANSWER_FILE).write_text("{broken", encoding="utf-8")
    elif defect == "missing-answer-json":
        (target / ANSWER_FILE).unlink()
    elif defect == "damaged-output":
        next(target.glob("*.tpk")).write_bytes(b"corrupted")
    elif defect == "missing-attestation":
        document = load_json(target / ANSWER_FILE, "answer")
        document.pop("runtime_attestation")
        (target / ANSWER_FILE).write_bytes(canonical_json_bytes(document))
    elif defect == "extra-file":
        (target / "stray.txt").write_text("extra", encoding="utf-8")
    else:
        (root / COMMITTED_ANSWER_DIRECTORY / "stray.json").write_text("{}", encoding="utf-8")


def test_should_pass_and_hash_each_answer_file_once_when_both_networks_match_live(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a clean synthetic repository with live-matching cross-checked answers for both nets.
    root = tmp_path / "repo"
    folders = build_clean_repository(root)
    opened_files: list[str] = []
    real_answer_file = answer_file

    def tracked_answer_file(folder: Path, value: JsonValue, maximum: int | None) -> bytes:
        record = require_object(value, "answer file")
        opened_files.append(f"{folder.name}/{record['path']}")
        return real_answer_file(folder, value, maximum)

    monkeypatch.setattr(
        "kamerton_benchmark.forward_session.reference_answer.answer_file", tracked_answer_file
    )
    monkeypatch.setattr(committed_answers, "answer_file", tracked_answer_file)
    # When: the committed-answer audit runs and each answer is independently loaded by the reader.
    findings = audit_committed_reference_answers(root)
    audit_reads = list(opened_files)
    loaded = [
        load_reference_answer(
            root, require_object(load_json(folder / ANSWER_FILE, "answer")["identity"], "identity")
        )
        for folder in folders.values()
    ]
    # Then: zero findings are reported, each payload file is read once, and the reader loads both.
    expected_payload_files = len(folders) * 2
    assert findings == ()
    assert len(audit_reads) == expected_payload_files
    assert len(set(audit_reads)) == expected_payload_files
    assert all(answer is not None for answer in loaded)


def test_should_audit_the_requested_checkout_when_its_sources_differ(tmp_path: Path) -> None:
    # Given: two checkouts with identical answers, neither matching the import origin.
    first = tmp_path / "first"
    build_clean_repository(first)
    second = tmp_path / "second"
    shutil.copytree(first, second)
    subject = second / CANONICAL_PACKAGE / "runner/suite/suite_authority.py"
    subject.write_bytes(subject.read_bytes() + b"\n# Changed in the audited checkout.\n")

    # When: each checkout is audited, then the altered checkout loses its source tree.
    first_findings = audit_committed_reference_answers(first)
    second_findings = audit_committed_reference_answers(second)
    shutil.rmtree(second / CANONICAL_PACKAGE)
    missing_findings = audit_committed_reference_answers(second)

    # Then: only the first passes, and stale evidence is distinguished from absent evidence.
    assert first_findings == ()
    assert any(
        finding.rule_id == RULE_IDENTITY and "differs from live reference_source" in finding.message
        for finding in second_findings
    )
    (missing,) = missing_findings
    assert missing.subject == CANONICAL_PACKAGE.as_posix()
    assert "cannot derive live canonical reference source" in missing.message


def test_should_refuse_cross_check_when_weights_identity_is_not_an_object() -> None:
    # Given: a matched comparison, but no weights identity to bind it to.
    document: JsonObject = {"initialization_cross_check": matched_cross_check(1, NETWORK_1_SHA, 0)}
    # When: the standalone helper validates the comparison.
    defect = cross_check_defect(document, {"weights": "missing"})
    # Then: it reports the invalid weights identity.
    assert defect == "identity.weights must be an object to verify initialization_cross_check"


@pytest.mark.parametrize(
    ("mutation_kind", "expected_fragment"),
    [
        pytest.param("file-count", "file_count=106", id="stale-file-count"),
        pytest.param("sha256", "sha256='000000000000'", id="stale-source-sha256"),
        pytest.param("top-level", "top-level reference_source", id="top-level-source-mismatch"),
    ],
)
def test_should_fail_when_stored_answer_carries_planted_stale_reference_source(
    tmp_path: Path,
    mutation_kind: str,
    expected_fragment: str,
) -> None:
    # Given: a synthetic repository whose Network 2 answer carries a planted stale reference_source.
    root = tmp_path / "repo"
    folders = build_clean_repository(root)
    shutil.rmtree(folders["network_2"])
    stale_source = reference_source_at(root)
    stale_source["file_count" if mutation_kind == "file-count" else "sha256"] = (
        106 if mutation_kind == "file-count" else ("0" if mutation_kind == "sha256" else "f") * 64
    )
    identity_over: JsonObject | None = (
        None if mutation_kind == "top-level" else {"reference_source": stale_source}
    )
    planted = write_committed_answer_fixture(
        root,
        NETWORK_2_PROFILE,
        AnswerFixtureOptions(
            weights_seed_hex=NETWORK_2_SHA,
            identity_overrides=identity_over,
            document_overrides={"reference_source": stale_source},
        ),
    )
    # When: the committed-answer audit runs.
    findings = audit_committed_reference_answers(root)
    # Then: the stale folder fails REF_ANSWER_IDENTITY with guidance and triggers batch-1 missing.
    identity_findings = [item for item in findings if item.rule_id == RULE_IDENTITY]
    missing_findings = [item for item in findings if item.rule_id == RULE_MISSING]
    assert any(
        planted.name in item.subject and expected_fragment in item.message
        for item in identity_findings
    )
    assert any("network_2" in item.message for item in missing_findings)
    rendered = identity_findings[0].render()
    assert "Why:" in rendered and "Fix:" in rendered
    assert "--cross-check-initialization" in rendered
    assert "benchmarks/reference-answers/" in rendered
    assert "source-tree audit" in rendered and "before committing" in rendered


_NET2_BYTES = 302_152_064


def _cc_override(value: JsonValue) -> JsonObject:
    return {"initialization_cross_check": value}


@pytest.mark.parametrize(
    ("doc_override", "drop_fields", "expected_fragment"),
    [
        pytest.param(_cc_override(None), (), "missing or null", id="null-cross-check"),
        pytest.param(
            None, ("initialization_cross_check",), "missing or null", id="missing-cross-check"
        ),
        pytest.param(
            _cc_override({"status": "skipped", "elapsed_ns": 0}),
            (),
            "differs from 'matched'",
            id="non-matched-status",
        ),
        pytest.param(_cc_override("matched"), (), "must be an object", id="non-object-cross-check"),
        pytest.param(
            _cc_override({"status": "matched", "producer": CROSS_CHECK_PRODUCER, "elapsed_ns": 1}),
            (),
            "missing compared weights byte_count or sha256",
            id="missing-digest-fields",
        ),
        pytest.param(
            _cc_override(matched_cross_check(_NET2_BYTES, "0" * 64, 1)),
            (),
            "initialization_cross_check.sha256",
            id="mismatched-sha256",
        ),
        pytest.param(
            _cc_override(matched_cross_check(1024, NETWORK_2_SHA, 1)),
            (),
            "initialization_cross_check.byte_count",
            id="mismatched-byte-count",
        ),
        pytest.param(
            _cc_override(
                {**matched_cross_check(_NET2_BYTES, NETWORK_2_SHA, 1), "byte_count": True}
            ),
            (),
            "must be a positive integer",
            id="boolean-byte-count",
        ),
        pytest.param(
            _cc_override({**matched_cross_check(_NET2_BYTES, NETWORK_2_SHA, 1), "extra": True}),
            (),
            "must carry exact fields",
            id="extra-field",
        ),
        pytest.param(
            _cc_override(matched_cross_check(_NET2_BYTES, NETWORK_2_SHA, -1)),
            (),
            "elapsed_ns -1 must be a nonnegative integer",
            id="negative-elapsed",
        ),
        pytest.param(
            _cc_override(
                {**matched_cross_check(_NET2_BYTES, NETWORK_2_SHA, 1), "producer": "wrong"}
            ),
            (),
            "producer 'wrong' differs from",
            id="wrong-producer",
        ),
    ],
)
def test_should_refuse_committed_answer_when_initialization_cross_check_is_absent_or_unmatched(
    tmp_path: Path,
    doc_override: JsonObject | None,
    drop_fields: tuple[str, ...],
    expected_fragment: str,
) -> None:
    # Given: a synthetic repository whose Network 2 answer lacks a matched PRNG-001 cross-check.
    root = tmp_path / "repo"
    folders = build_clean_repository(root)
    shutil.rmtree(folders["network_2"])
    planted = write_committed_answer_fixture(
        root,
        NETWORK_2_PROFILE,
        AnswerFixtureOptions(
            weights_seed_hex=NETWORK_2_SHA,
            document_overrides=doc_override,
            drop_document_fields=drop_fields,
        ),
    )
    # When: the committed-answer audit runs on the unverified weights answer.
    findings = audit_committed_reference_answers(root)
    # Then: REF_ANSWER_IDENTITY refuses the folder and batch-1 coverage flags network_2 as missing.
    assert any(
        item.rule_id == RULE_IDENTITY
        and planted.name in item.subject
        and expected_fragment in item.message
        for item in findings
    )
    assert any(item.rule_id == RULE_MISSING and "network_2" in item.message for item in findings)


def test_should_fail_when_stored_answer_folder_digest_differs_from_identity(
    tmp_path: Path,
) -> None:
    # Given: a synthetic repository whose Network 1 answer sits in a misnamed folder.
    root = tmp_path / "repo"
    folders = build_clean_repository(root)
    expected_name = folders["network_1"].name
    renamed = folders["network_1"].with_name("deadbeef" * 4)
    folders["network_1"].rename(renamed)
    # When: the committed-answer audit runs.
    findings = audit_committed_reference_answers(root)
    # Then: REF_ANSWER_FOLDER_DIGEST names both the actual folder and recomputed digest.
    digest_findings = [item for item in findings if item.rule_id == RULE_FOLDER_DIGEST]
    assert len(digest_findings) == 1
    assert renamed.name in digest_findings[0].subject
    assert expected_name in digest_findings[0].message


@pytest.mark.parametrize(
    ("mutation", "expected_fragment"),
    [
        pytest.param("reference_profile", "reference_profile", id="stale-reference-profile"),
        pytest.param("initialization_input", "initialization_input", id="altered-seed"),
        pytest.param("examples", "examples digest", id="altered-examples-digest"),
        pytest.param("example_count", "example_count", id="altered-example-count"),
        pytest.param("weights", "weights byte_count", id="altered-weights-byte-count"),
        pytest.param("model_configuration", "no committed network profile", id="unknown-model"),
        pytest.param("oversized_model", "exceed", id="out-of-range-weights-budget"),
        pytest.param("parameters", "top-level parameters", id="mismatched-parameters"),
        pytest.param("missing_field", "missing examples", id="missing-identity-field"),
        pytest.param("extra_field", "unexpected unexpected_extra", id="extra-identity-field"),
        pytest.param(
            "unsupported_schema", "unsupported committed answer identity schema", id="single-schema"
        ),
    ],
)
def test_should_fail_when_stored_identity_field_differs_from_live_inputs(
    tmp_path: Path, mutation: str, expected_fragment: str
) -> None:
    # Given: a synthetic repository with one planted identity defect on Network 1's answer.
    root = tmp_path / "repo"
    folders = build_clean_repository(root)
    shutil.rmtree(folders["network_1"])
    planted = _plant_identity_mutation(root, mutation)
    # When: the committed-answer audit runs.
    findings = audit_committed_reference_answers(root)
    # Then: REF_ANSWER_IDENTITY names the planted folder and specific mismatch without crashing.
    identity_findings = [item for item in findings if item.rule_id == RULE_IDENTITY]
    assert any(
        planted.name in item.subject and expected_fragment in item.message
        for item in identity_findings
    )


@pytest.mark.parametrize(
    ("defect", "expected_rule"),
    [
        pytest.param("malformed-json", RULE_FORMAT, id="malformed-answer-json"),
        pytest.param("missing-answer-json", RULE_FORMAT, id="missing-answer-json"),
        pytest.param("damaged-output", RULE_FORMAT, id="damaged-output-bytes"),
        pytest.param("missing-attestation", RULE_FORMAT, id="missing-attestation"),
        pytest.param("extra-file", RULE_FORMAT, id="unexpected-extra-file"),
        pytest.param("symlink-answer-json", RULE_FORMAT, id="symlink-answer-json"),
        pytest.param("symlink-extra-entry", RULE_FORMAT, id="symlink-extra-entry"),
        pytest.param("symlink-answer-dir", RULE_DIRECTORY, id="symlink-answer-dir"),
        pytest.param("symlink-answers-root", RULE_DIRECTORY, id="symlink-answers-root"),
        pytest.param("symlink-benchmarks-parent", RULE_DIRECTORY, id="symlink-benchmarks-parent"),
        pytest.param("stray-root-file", RULE_DIRECTORY, id="stray-top-level-file"),
    ],
)
def test_should_fail_when_stored_answer_folder_is_damaged_or_has_symlinks(
    tmp_path: Path, defect: str, expected_rule: str
) -> None:
    # Given: a synthetic repository with one structural, payload, or symlink defect.
    root = tmp_path / "repo"
    folders = build_clean_repository(root)
    _plant_structural_defect(root, folders["network_1"], defect)
    # When: the committed-answer audit runs.
    findings = audit_committed_reference_answers(root)
    # Then: the defect is refused with the expected structural rule.
    assert any(item.rule_id == expected_rule for item in findings)


@pytest.mark.parametrize(
    ("dtype", "width"),
    [
        pytest.param(TensorDType.FP32, 1, id="wrong-output-dtype"),
        pytest.param(TensorDType.BF16, 2, id="wrong-output-width"),
    ],
)
def test_should_refuse_committed_answer_when_output_tensor_layout_differs(
    tmp_path: Path, dtype: TensorDType, width: int
) -> None:
    # Given: a committed bf16 answer whose output TensorPack has a mismatched dtype or shape.
    root = tmp_path / "repo"
    folders = build_clean_repository(root)
    shutil.rmtree(folders["network_1"])
    values = (
        np.ones((DISTINCT_EXAMPLE_COUNT, width), dtype="<f4").tobytes()
        if dtype is TensorDType.FP32
        else np.asarray(
            [bfloat16_bits_from_float64(1.0)] * (DISTINCT_EXAMPLE_COUNT * width), dtype="<u2"
        ).tobytes()
    )
    bad_output = encode_tensorpack(
        (
            TensorRecord(
                name=OUTPUT_NAME, dtype=dtype, shape=(DISTINCT_EXAMPLE_COUNT, width), payload=values
            ),
        )
    )
    planted = write_committed_answer_fixture(
        root, NETWORK_1_PROFILE, AnswerFixtureOptions(NETWORK_1_SHA, output_payload=bad_output)
    )
    # When: the committed-answer audit validates the answer payload.
    findings = audit_committed_reference_answers(root)
    # Then: REF_ANSWER_FORMAT refuses the unexpected output tensor layout.
    assert any(
        item.rule_id == RULE_FORMAT
        and planted.name in item.subject
        and "output tensor layout differs from expected" in item.message
        for item in findings
    )


def test_should_fail_when_duplicate_live_answers_exist_for_same_network(tmp_path: Path) -> None:
    # Given: a clean repository with a second live-matching answer for network_1.
    root = tmp_path / "repo"
    folders = build_clean_repository(root)
    duplicate = write_committed_answer_fixture(
        root, NETWORK_1_PROFILE, AnswerFixtureOptions("3" * 64)
    )
    # When: the committed-answer audit runs.
    findings = audit_committed_reference_answers(root)
    # Then: REF_ANSWER_DUPLICATE refuses the second answer naming both folders and the count.
    duplicates = [item for item in findings if item.rule_id == RULE_DUPLICATE]
    assert len(duplicates) == 1
    first_name, second_name = sorted((folders["network_1"].name, duplicate.name))
    assert second_name in duplicates[0].subject
    assert first_name in duplicates[0].message
    assert str(DISTINCT_EXAMPLE_COUNT) in duplicates[0].message


def test_should_report_accurate_subject_when_live_source_or_profile_derivation_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: missing NUMERICS-001.json, a missing-witnesses error, and a source-closure error.
    root = tmp_path / "repo"
    root.mkdir()
    stage_reference_source_fixture(SOURCE_ROOT, root)
    # When: live profile derivation fails (missing file and missing witnesses), then source fails.
    profile_findings = audit_committed_reference_answers(root)

    def missing_witnesses(_root: Path) -> JsonObject:
        raise ModuleNotFoundError("No module named 'witnesses'")

    monkeypatch.setattr(committed_answers, "reference_profile", missing_witnesses)
    witness_findings = audit_committed_reference_answers(root)

    def broken_source(_root: Path) -> JsonObject:
        raise BenchmarkError("BENCH_REFERENCE_SOURCE", "closure unavailable")

    monkeypatch.setattr(committed_answers, "reference_source_at", broken_source)
    source_findings = audit_committed_reference_answers(root)
    # Then: each failure returns a clean finding with accurate non-rebuild guidance.
    assert len(profile_findings) == 1
    assert profile_findings[0].subject == NUMERICS_DECISION.as_posix()
    assert "PYTHONPATH" in profile_findings[0].render()
    assert "reference-answer" not in profile_findings[0].render()
    assert len(witness_findings) == 1
    assert witness_findings[0].rule_id == RULE_IDENTITY
    assert "witnesses" in witness_findings[0].message
    assert "reference-answer" not in witness_findings[0].render()
    assert len(source_findings) == 1
    assert source_findings[0].subject == "canonical-reference/src/kamerton_canonical"
    assert "closure unavailable" in source_findings[0].message
    assert "PYTHONPATH" in source_findings[0].render()
    assert "reference-answer" not in source_findings[0].render()
    assert "Why:" in finding_guidance(RULE_PLAN_INVALID)
    assert "Fix:" in finding_guidance(RULE_PLAN_INVALID)
