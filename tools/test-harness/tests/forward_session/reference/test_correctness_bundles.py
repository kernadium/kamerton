"""Cold-cache weight synthesis and sealed correctness bundles before timing manifest seal."""

from __future__ import annotations

from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import measurement.test_benchmark_measurement_execution as measurement_fixtures
import pytest
from kamerton_benchmark.cli import COMMAND_SCHEMA
from kamerton_benchmark.forward_session import reference_check
from kamerton_benchmark.forward_session.parameters import SESSION_BASIS
from kamerton_benchmark.forward_session.reference.words import NOT_ASSESSED_AGAINST_TOL001
from kamerton_benchmark.forward_session.reference_answer import (
    ANSWER_FILE,
    load_reference_answer,
)
from kamerton_benchmark.forward_session.reference_examples import (
    SYNTHESIZED_WEIGHTS_PRODUCER,
    compute_plan_answers,
)
from kamerton_benchmark.forward_session.reference_record import (
    CORRECTNESS_MANIFEST_SCHEMA,
    CORRECTNESS_RECORD_SCHEMA,
    check_path,
    load_reference_check,
    seal_forward_correctness_bundles,
    summarize_correctness_bundles,
    verify_manifest_correctness,
)
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    load_json,
    require_array,
    require_object,
    sha256_bytes,
    validate_public_document,
)
from kamerton_benchmark.measurement import measurement_execution
from kamerton_benchmark.measurement.measurement_execution import CellWork
from kamerton_benchmark.measurement.measurement_work import StorageContext
from kamerton_benchmark.models import BenchmarkCell, BenchmarkPlan
from kamerton_benchmark.preview.preview_caveats import reference_text
from kamerton_benchmark.publication.assessment import assess_result_bundle
from kamerton_benchmark.storage.artifacts import MANIFEST_SCHEMA
from kamerton_benchmark.storage.store import FileStore
from kamerton_canonical.diagnostics.elementary_envelope import (
    canonical_elementary_envelope_catalog,
)
from kamerton_canonical.diagnostics.tolerance_resolution import (
    ResolvedEffectiveBounds,
    resolve_effective_absolute_bounds,
)
from ordinary_session_test_support import SOURCE_BINDING

from forward_session.support import time_budget_parameters as session_parameters

from .reference_support import (
    EXECUTION,
    PLAN_FOLDER,
    SOURCE_ROOT,
    answer_output,
    answer_weights,
    answered_root,
    moved_word,
    run_answer_command,
    stored_answer,
    weights_directory,
    write_examples_plan,
    write_plan,
    write_result,
)

_REPO_ROOT = Path(__file__).resolve().parents[5]
_STEP_COUNT = 4
_RESULT_ID = "a" * 64
_MEASURED_TIME_NS = 1_000_000_000

measured_bundle = measurement_fixtures.measured_bundle


def _object(value: JsonValue) -> JsonObject:
    assert isinstance(value, dict)
    return value


def _resolve_output_floor(monkeypatch: pytest.MonkeyPatch, root: Path) -> None:
    answer = load_reference_answer(root, _object(stored_answer(root)["identity"]))
    assert answer is not None and answer.asset is not None
    resolution = resolve_effective_absolute_bounds(
        concrete_absolute_floors={
            row.comparison_id: row.concrete_absolute_floor for row in answer.asset.comparisons
        },
        requirements=(),
        bindings=(),
        catalog=canonical_elementary_envelope_catalog(),
    )
    assert isinstance(resolution, ResolvedEffectiveBounds)
    monkeypatch.setattr(reference_check, "resolve_output_tolerance", lambda _asset: resolution)


def _second_route_plan(root: Path, existing_plan: Path) -> Path:
    document = load_json(root / existing_plan, "existing plan")
    cells = require_array(document["cells"], "cells")
    cell = dict(require_object(cells[0], "cell"))
    route_execution = dict(EXECUTION)
    document["cells"] = [{**cell, "requested_execution": route_execution, "cell_id": "route-two"}]
    alternate = PLAN_FOLDER / "plan-route-two.json"
    (root / alternate).write_bytes(canonical_json_bytes(document))
    return alternate


def _timing_work_bundle(
    store: FileStore,
    root: Path,
    output: bytes,
    weights: JsonObject,
    *,
    cell_id: str = "cell-forward",
) -> tuple[Path, JsonObject, JsonObject]:
    """Create an unpublished work directory before report.json or manifest.json exist."""
    source_bundle = write_result(store.root / "seed-stage", root, [(_STEP_COUNT, output, weights)])
    work = store.create_work_directory("job-forward", cell_id)
    (work / "profile.json").write_bytes((source_bundle / "profile.json").read_bytes())
    (work / "plan.json").write_bytes((root / PLAN_FOLDER / "plan.json").read_bytes())
    sample_src = source_bundle / "samples/sample-0"
    sample_dst = work / "samples/sample-0"
    sample_dst.mkdir(parents=True)
    for name in ("loss-output", "request.json", "worker-response.json"):
        (sample_dst / name).write_bytes((sample_src / name).read_bytes())
    binding: JsonObject = {
        **SOURCE_BINDING,
        "source_commit": "0" * 40,
        "source_tree": "1" * 40,
        "executable_sha256": "2" * 64,
        "engine_id": "TEST_ONLY_ENGINE",
        "build_configuration": {"backend_id": "TEST_ONLY_BACKEND"},
        "qualification": None,
        "prior_accepted_route_evidence_bound": False,
        "git_history_present": True,
        "git_status_clean": True,
    }
    execution: JsonObject = {
        **EXECUTION,
        "engine_id": "TEST_ONLY_ENGINE",
        "backend_id": "TEST_ONLY_BACKEND",
    }
    observations: list[JsonValue] = [
        {
            "position": {"stage": "score", "ordinal": 0},
            "sample": {
                "sample_id": "sample-0",
                "step_count": _STEP_COUNT,
                "sample_output_loss": {
                    "output": {"byte_count": str(len(output)), "sha256": sha256_bytes(output)},
                    "retained_output_path": "loss-output",
                },
            },
        }
    ]
    raw: JsonObject = {
        "schema": "kamerton.benchmark-measurement-observations/v1",
        "campaign_id": "campaign-" + "3" * 64,
        "cell_id": cell_id,
        "decision_digests": {"MEAS-001": "4" * 64, "SCEN-001": "5" * 64},
        "declared_cell_ids": [cell_id],
        "job_id": "job-forward",
        "plan_id": "plan-forward",
        "plan_sha256": sha256_bytes((work / "plan.json").read_bytes()),
        "result_identity": _RESULT_ID,
        "state_directory_id": store.directory_identity,
        "report_kind": "benchmark",
        "timing_scope": "warmed_ordinary_forward_session_completed_work",
        "binding": binding,
        "binding_sha256": sha256_bytes(canonical_json_bytes(binding)),
        "requested_execution": execution,
        "requested_execution_sha256": sha256_bytes(canonical_json_bytes(execution)),
        "forward_session": {"intervals": observations},
    }
    identity: JsonObject = {"result_identity": _RESULT_ID}
    return work, raw, identity


def _session_report(raw: JsonObject) -> JsonObject:
    return {
        "result_identity": _RESULT_ID,
        "report_kind": "benchmark",
        "measurement_basis": SESSION_BASIS,
        "requested_execution": raw["requested_execution"],
        "inference_speed": {"status": "observed", "median_ns": str(_MEASURED_TIME_NS)},
    }


def _seal_and_publish(
    store: FileStore,
    work: Path,
    raw: JsonObject,
    entries: list[JsonValue],
) -> tuple[Path, JsonObject, JsonObject]:
    report = _session_report(raw)
    (work / "raw.json").write_bytes(canonical_json_bytes(raw))
    (work / "report.json").write_bytes(canonical_json_bytes(report))
    manifest: JsonObject = {
        "artifact_kind": "cell_result",
        "campaign_id": raw["campaign_id"],
        "cell_id": raw["cell_id"],
        "correctness_bundles": entries,
        "decision_digests": raw["decision_digests"],
        "declared_cell_ids": raw["declared_cell_ids"],
        "file_count": 2,
        "files": [
            {
                "path": "raw.json",
                "byte_count": len(canonical_json_bytes(raw)),
                "sha256": sha256_bytes(canonical_json_bytes(raw)),
            },
            {
                "path": "report.json",
                "byte_count": len(canonical_json_bytes(report)),
                "sha256": sha256_bytes(canonical_json_bytes(report)),
            },
        ],
        "immutable": True,
        "job_id": raw["job_id"],
        "measurement_claim": "none",
        "orchestration_only": True,
        "plan_id": raw["plan_id"],
        "plan_sha256": raw["plan_sha256"],
        "publication_eligible": False,
        "result_identity": _RESULT_ID,
        "schema": MANIFEST_SCHEMA,
        "state_directory_id": store.directory_identity,
    }
    (work / "manifest.json").write_bytes(canonical_json_bytes(manifest))
    validate_public_document(_REPO_ROOT, "cell-artifact-manifest.schema.json", manifest)
    published = (
        store.root / "results" / str(raw["job_id"]) / str(raw["cell_id"]) / ("result-" + _RESULT_ID)
    )
    published.parent.mkdir(parents=True, exist_ok=True)
    work.rename(published)
    return published.resolve(strict=True), manifest, report


def test_should_synthesize_seeded_weights_when_reference_answer_cache_is_cold(
    tmp_path: Path,
) -> None:
    # Given: a prepared plan with empty weights and answers caches.
    root = tmp_path / "repository"
    plan = write_plan(root)
    assert not weights_directory(root).exists()

    # When: reference-answer runs in the pinned generation profile on the cold cache.
    status, envelope = run_answer_command(root, plan)

    # Then: initial weights are synthesized once, cached cleanly, and the answer is stored.
    assert status == 0, envelope
    data = _object(envelope["data"])
    digest = _object(data["weights"])
    cached = sorted(child.name for child in weights_directory(root).iterdir())
    assert cached == [f"{digest['sha256']}.json", f"{digest['sha256']}.tpk"]
    answer = stored_answer(root)
    assert answer["initialization_cross_check"] is None
    assert _object(answer["parameters"])["sha256"] == digest["sha256"]
    assert _object(answer["producers"])["weights"] == SYNTHESIZED_WEIGHTS_PRODUCER


def test_should_reuse_synthesized_weights_and_answers_across_routes_when_workload_matches(
    tmp_path: Path,
) -> None:
    # Given: a cold-cache batch-600 repeated-examples plan for route 1.
    root = tmp_path / "repository"
    plan_one, _examples = write_examples_plan(root, 600)
    plan_two = _second_route_plan(root, plan_one)

    # When: route 1 computes reference answers on cold cache and route 2 asks afterward.
    status_one, envelope_one = run_answer_command(root, plan_one)
    status_two, envelope_two = run_answer_command(root, plan_two)

    # Then: route 2 reuses the shared weights and answer with zero recomputation.
    assert status_one == 0 and status_two == 0
    first_rows = require_array(_object(envelope_one["data"])["answers"], "answers")
    second_rows = require_array(_object(envelope_two["data"])["answers"], "answers")
    assert [_object(row)["existing"] for row in first_rows] == [False]
    assert [_object(row)["existing"] for row in second_rows] == [True]
    assert _object(envelope_two["data"])["weights_load_elapsed_ns"] is None
    assert _object(envelope_one["data"])["weights"] == _object(envelope_two["data"])["weights"]


def test_should_refuse_cold_cache_synthesis_when_not_under_pinned_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a cold-cache plan in a process missing the pinned NUMERICS-001 settings.
    root = tmp_path / "repository"
    plan = write_plan(root)
    monkeypatch.delenv("OPENBLAS_CORETYPE", raising=False)

    # When: cold-cache synthesis runs outside the pinned profile.
    with pytest.raises(BenchmarkError) as refusal:
        compute_plan_answers(root, plan, weights_directory(root))

    # Then: it refuses before writing weights or answers.
    assert refusal.value.code == "BENCH_REFERENCE_PROFILE"
    assert not weights_directory(root).exists()
    assert not (root / "build/benchmark/reference-answers").exists()


def test_should_keep_selected_weights_strict_when_explicit_digest_is_absent(
    tmp_path: Path,
) -> None:
    # Given: a cold-cache plan where caller explicitly names a non-existent --weights digest.
    root = tmp_path / "repository"
    plan = write_plan(root)

    # When: explicit digest selection runs without caching matching weights.
    with pytest.raises(BenchmarkError) as refusal:
        compute_plan_answers(root, plan, weights_directory(root), selected="0" * 64)

    # Then: explicit digest selection refuses rather than substituting synthesized weights.
    assert refusal.value.code == "BENCH_REFERENCE_WEIGHTS"


def _publish_sealed_bundle(
    root: Path,
    output: bytes,
    weights: JsonObject,
    *,
    require_preexisting: bool = False,
) -> tuple[Path, JsonObject, JsonObject, JsonObject, list[JsonValue]]:
    with closing(FileStore(root / "build/benchmark")) as store:
        work, raw, identity = _timing_work_bundle(store, root, output, weights)
        if require_preexisting:
            assert not (work / "report.json").exists() and not (work / "manifest.json").exists()
        entries = seal_forward_correctness_bundles(root, store, work, raw)
        assert entries is not None
        if require_preexisting:
            assert len(entries) == 1
        published, manifest, _report = _seal_and_publish(store, work, raw, entries)
    return published, manifest, identity, raw, entries


def test_should_bind_the_manifest_one_way_when_correctness_seals_before_the_report_exists(
    tmp_path: Path,
) -> None:
    # Given: stored reference answers and a work bundle before report.json or manifest.json exist.
    root, _plan = answered_root(tmp_path, batch_size=1, with_network_examples=True)

    # When: correctness bundle sealing runs before timing manifest and report creation.
    published, manifest, identity, raw, entries = _publish_sealed_bundle(
        root, answer_output(root), answer_weights(root), require_preexisting=True
    )

    # Then: manifest names the bundle outside files[] with a one-way binding (no report_sha256).
    ref = require_object(entries[0], "correctness ref")
    sealed_dir = root / "build/benchmark" / str(ref["path"])
    assert sorted(child.name for child in sealed_dir.iterdir()) == ["manifest.json", "record.json"]
    sealed_manifest = load_json(sealed_dir / "manifest.json", "sealed manifest", canonical=True)
    sealed_record = load_json(sealed_dir / "record.json", "sealed record", canonical=True)
    assert sealed_manifest["schema"] == CORRECTNESS_MANIFEST_SCHEMA
    assert sealed_record["schema"] == CORRECTNESS_RECORD_SCHEMA
    assert "report_sha256" not in require_object(sealed_record["binding"], "binding")
    assert str(ref["path"]) not in {
        require_object(item, "file")["path"] for item in require_array(manifest["files"], "files")
    }
    verified = verify_manifest_correctness(published, manifest, identity, raw)
    assert len(verified) == 1
    assert load_reference_check(published) == sealed_record
    assert sealed_record["outcome"] == "within_tolerance"
    assert sealed_record["status"] == "verified"
    assert sealed_record["reason"] == NOT_ASSESSED_AGAINST_TOL001
    assert summarize_correctness_bundles(entries)["status"] == "verified"


@pytest.mark.parametrize(
    ("outcome", "expected_status", "steps"),
    [
        pytest.param("verified", "verified", 0, id="within-tolerance"),
        pytest.param("failed", "failed", 12288, id="outside-tolerance"),
        pytest.param("not_verified", "not_verified", 0, id="missing-reference-answer"),
    ],
)
def test_should_report_verified_failed_or_not_verified_when_outcomes_vary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    outcome: str,
    expected_status: str,
    steps: int,
) -> None:
    # Given: stored answers (removed for not_verified) and matching or moved session outputs.
    if outcome == "not_verified":
        root = tmp_path / "repository"
        write_plan(root)
        output = b"unverified-output"
        weights: JsonObject = {"byte_count": 1, "sha256": "0" * 64}
    else:
        root, _plan = answered_root(tmp_path, batch_size=1, with_network_examples=True)
        _resolve_output_floor(monkeypatch, root)
        output = moved_word(answer_output(root), steps)
        weights = answer_weights(root)

    published, manifest, identity, raw, entries = _publish_sealed_bundle(root, output, weights)

    # When: manifest verification and the reference-check projection read the published bundle.
    verify_manifest_correctness(published, manifest, identity, raw)
    record = load_reference_check(published)

    # Then: missing answers yield no bundle and no check; checked runs map verified/failed.
    assert summarize_correctness_bundles(entries)["status"] == expected_status
    if outcome == "not_verified":
        assert entries == [] and record is None
    else:
        assert len(entries) == 1 and record is not None
        assert _object(entries[0])["status"] == record["status"] == expected_status


def test_should_show_the_sealed_verdict_on_the_preview_page_when_no_sidecar_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a published within-tolerance bundle whose only check is its sealed correctness bundle.
    root, _plan = answered_root(tmp_path, batch_size=1, with_network_examples=True)
    _resolve_output_floor(monkeypatch, root)
    published, *_rest = _publish_sealed_bundle(root, answer_output(root), answer_weights(root))
    assert not check_path(published).exists()

    # When: the preview page words the result's reference check.
    text = reference_text(load_reference_check(published))

    # Then: it shows the sealed verdict rather than "outputs not checked".
    assert text.startswith("matches the reference within tolerance (")
    assert "(0 values compared" not in text


@pytest.mark.parametrize(
    "fault",
    [
        pytest.param("missing_bundle", id="missing-bundle"),
        pytest.param("tampered_record", id="tampered-record"),
        pytest.param("extra_file", id="extra-file"),
        pytest.param("swapped_output", id="swapped-output"),
        pytest.param("non_forward_claim", id="non-forward-claim"),
    ],
)
def test_should_refuse_verification_when_correctness_bundle_or_binding_is_tampered(
    tmp_path: Path, fault: str
) -> None:
    # Given: a published forward-session bundle naming a sealed correctness bundle.
    root, _plan = answered_root(tmp_path, batch_size=1, with_network_examples=True)
    published, manifest, identity, raw, entries = _publish_sealed_bundle(
        root, answer_output(root), answer_weights(root), require_preexisting=True
    )

    # When: the sealed correctness bundle or timing link is altered.
    ref = require_object(entries[0], "ref")
    sealed_dir = root / "build/benchmark" / str(ref["path"])
    if fault == "missing_bundle":
        (sealed_dir / "record.json").unlink()
        (sealed_dir / "manifest.json").unlink()
        sealed_dir.rmdir()
    elif fault == "tampered_record":
        record = load_json(sealed_dir / "record.json", "record", canonical=True)
        record["compared_value_count"] = 999
        (sealed_dir / "record.json").write_bytes(canonical_json_bytes(record))
    elif fault == "extra_file":
        (sealed_dir / "stray.txt").write_bytes(b"stray")
    elif fault == "swapped_output":
        altered = moved_word(answer_output(root), 1)
        (published / "samples/sample-0/loss-output").write_bytes(altered)
    else:
        raw["report_kind"] = "correctness"

    # Then: verification fails closed with BENCH_CORRECTNESS_BUNDLE or BENCH_REFERENCE_CHECK.
    expected_code = (
        "BENCH_REFERENCE_CHECK" if fault == "swapped_output" else "BENCH_CORRECTNESS_BUNDLE"
    )
    with pytest.raises(BenchmarkError) as refusal:
        verify_manifest_correctness(published, manifest, identity, raw)
    assert refusal.value.code == expected_code


def test_should_seal_not_verified_bundle_when_answer_verification_raises_on_corrupt_answer(
    tmp_path: Path,
) -> None:
    # Given: a stored reference answer file corrupted after computation.
    root, _plan = answered_root(tmp_path, batch_size=1, with_network_examples=True)
    name = str(_object(stored_answer(root)["output"])["path"])
    folder = next((root / "build/benchmark/reference-answers").iterdir())
    (folder / name).write_bytes(answer_output(root) + b"\0")
    assert (folder / ANSWER_FILE).is_file()

    # When: correctness sealing runs before timing publication.
    with closing(FileStore(root / "build/benchmark")) as store:
        work, raw, _identity = _timing_work_bundle(
            store, root, answer_output(root), answer_weights(root)
        )
        entries = seal_forward_correctness_bundles(root, store, work, raw)

    # Then: sealing succeeds non-fatally, recording not_assessed / reference_check_failed.
    assert entries is not None and len(entries) == 1
    ref = _object(entries[0])
    assert (ref["status"], ref["outcome"]) == ("not_verified", "not_assessed")
    sealed_record = load_json(root / "build/benchmark" / str(ref["path"]) / "record.json", "record")
    assert sealed_record["reason"] == "reference_check_failed"
    assert _object(sealed_record["error"])["code"] == "BENCH_REFERENCE_ANSWER"


def _schema_refusals(assessment: JsonObject) -> dict[str, str]:
    """Refusal code by schema, for both public schemas that admit a publication assessment."""
    envelope: JsonObject = {
        "schema": COMMAND_SCHEMA,
        "command": "verify-report",
        "status": "success",
        "data": assessment,
        "errors": [],
    }
    codes: dict[str, str] = {}
    for name, document in (
        ("publication-assessment.schema.json", assessment),
        ("command-envelope.schema.json", envelope),
    ):
        try:
            validate_public_document(_REPO_ROOT, name, document)
        except BenchmarkError as error:
            codes[name] = error.code
    return codes


def _assessed(measured_bundle: Path) -> JsonObject:
    repo_root = (
        SOURCE_ROOT if (SOURCE_ROOT / "spec/decisions").is_dir() else measured_bundle.parents[5]
    )
    return assess_result_bundle(measured_bundle, repo_root)


def test_should_seal_correctness_before_manifest_when_finish_and_publish_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a timed forward work bundle and stored answers entering _finish_and_publish.
    root, _plan = answered_root(tmp_path, batch_size=1, with_network_examples=True)
    _resolve_output_floor(monkeypatch, root)
    with closing(FileStore(root / "build/benchmark")) as store:
        work, raw, identity = _timing_work_bundle(
            store, root, answer_output(root), answer_weights(root)
        )
        raw["measurement_parameters"] = session_parameters()
        observed_before_manifest: list[int] = []

        def report_spy(raw_doc: JsonObject, *, policy_root: Path | None = None) -> JsonObject:
            assert policy_root == root and not (work / "manifest.json").exists()
            observed_before_manifest.append(
                len(list((store.root / "correctness-bundles").iterdir()))
            )
            return _session_report(raw_doc)

        monkeypatch.setattr(measurement_execution, "derive_measurement_report", report_spy)
        cell = cast(BenchmarkCell, SimpleNamespace(cell_id=raw["cell_id"]))
        plan = cast(
            BenchmarkPlan,
            SimpleNamespace(
                measurement_parameters=raw["measurement_parameters"],
                decision_digests=raw["decision_digests"],
                plan_id=raw["plan_id"],
                source_sha256=raw["plan_sha256"],
                cells=[cell],
            ),
        )

        # When: _finish_and_publish seals correctness and publishes bundle documents.
        measurement_execution._finish_and_publish(
            root, StorageContext(store, work), CellWork(plan, cell), raw
        )
        manifest = load_json(work / "manifest.json", "manifest", canonical=True)
        resolved_work, resolved_state = work.resolve(strict=True), store.root.resolve(strict=True)

    # Then: correctness was sealed before manifest.json and validates end-to-end.
    assert observed_before_manifest == [1]
    validate_public_document(_REPO_ROOT, "cell-artifact-manifest.schema.json", manifest)
    entries = require_array(manifest["correctness_bundles"], "correctness bundles")
    assert len(entries) == 1 and _object(entries[0])["status"] == "verified"
    verify_manifest_correctness(resolved_work, manifest, identity, raw, state_root=resolved_state)


def test_should_include_correctness_metadata_when_assessing_published_bundle(
    measured_bundle: Path,
) -> None:
    # Given: a real verified measurement bundle without forward correctness bundles.
    sample_entry: JsonObject = {
        "bundle_id": "correctness-" + "0" * 32,
        "kind": "forward_reference_check",
        "path": "correctness-bundles/correctness-" + "0" * 32,
        "manifest_sha256": "1" * 64,
        "record_sha256": "2" * 64,
        "status": "verified",
        "outcome": "within_tolerance",
        "compared_value_count": 16,
    }

    # When: publication assessment inspects the bundle against publication-assessment.schema.json.
    assessment = _assessed(measured_bundle)

    # Then: both publication assessment and verify-report schemas accept empty or sealed entries.
    assert assessment["correctness_bundles"] == []
    assert _object(assessment["correctness"])["status"] == "not_verified"
    assert _schema_refusals(assessment) == {}
    sealed: JsonObject = {
        **assessment,
        "correctness": summarize_correctness_bundles([sample_entry]),
        "correctness_bundles": [sample_entry],
    }
    assert _schema_refusals(sealed) == {}


@pytest.mark.parametrize(
    "field",
    [
        pytest.param("correctness", id="summary"),
        pytest.param("correctness_bundles", id="bundle-references"),
    ],
)
def test_should_refuse_an_assessment_when_a_correctness_field_is_missing(
    measured_bundle: Path, field: str
) -> None:
    # Given: a current publication assessment with one correctness field removed.
    partial = {key: value for key, value in _assessed(measured_bundle).items() if key != field}

    # When: both public schemas that admit publication assessments validate it.
    refusals = _schema_refusals(partial)

    # Then: each schema refuses it, since the producer always emits both fields.
    assert sorted(refusals) == [
        "command-envelope.schema.json",
        "publication-assessment.schema.json",
    ]
