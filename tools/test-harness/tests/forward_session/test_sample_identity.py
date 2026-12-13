"""Real collection/identity/storage boundaries; synthetic preparation is not engine evidence."""

from contextlib import closing
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import NoReturn

import pytest
from benchmark_measurement_support import healthy_boundary
from kamerton_benchmark.forward_session.time_budget_collection import (
    CALIBRATION_COUNTS,
    TimeBudgetCollector,
    collect_time_budget_correctness,
)
from kamerton_benchmark.jsonio import BenchmarkError, JsonObject
from kamerton_benchmark.measurement import measurement_samples
from kamerton_benchmark.measurement.measurement_execution import MeasurementContext
from kamerton_benchmark.measurement.measurement_work import (
    SampleInvocation,
    SampleWork,
    StorageContext,
)
from kamerton_benchmark.models import load_plan
from kamerton_benchmark.results.report import derived_sample_id
from kamerton_benchmark.storage.store import FileStore

from .session_repo_support import forward_session_repository
from .test_collection import _context

_SCOPE: JsonObject = dict.fromkeys(
    (
        "binding_sha256",
        "cell_id",
        "job_id",
        "plan_sha256",
        "requested_execution_sha256",
        "result_identity",
    ),
    "TEST_ONLY",
)


def test_should_preserve_arm_pair_identity_when_session_stage_domain_is_used() -> None:
    # Given: A canonical arm/pair payload, independently hashed from its literal fields.
    arm_pair: JsonObject = {"arm": "A", "pair_index": 0, "ordinal": 0}
    expected = "sample-0a71ad7dfd1f69333fadf11faadb61ec175c3d66d6ba70f93a14ec51410f6970"
    # When: Both arm/pair and session-stage positioned samples use the production identity owner.
    assert derived_sample_id(_SCOPE, arm_pair) == expected
    stages = ("correctness", "calibration", "finish_reference", "score")
    ordinals = (0, 1)
    identities = {
        derived_sample_id(_SCOPE, {"stage": stage, "ordinal": ordinal})
        for stage in stages
        for ordinal in ordinals
    }
    # Then: Neither another stage nor another ordinal can alias the arm/pair sample or each other.
    assert len(identities) == len(stages) * len(ordinals) and expected not in identities
    assert derived_sample_id(_SCOPE, {**arm_pair, "duration_ns": 123}) == expected


@pytest.mark.parametrize(
    ("stage", "digest"),
    [
        pytest.param(
            "correctness",
            "9bfa0b8b9a3dbd424b343ae1d69f05d491154df90f2950169d49b9118d9b3610",
            id="correctness-9bfa0b8b9a3dbd424b343ae1d69f05d491154df90f2950169d49b9118d9b3610",
        ),
        pytest.param(
            "score",
            "39f3ae76b52886ac28bfb51b6efb76806ea2919e97b7049ef056e3406ce0e0a2",
            id="score-39f3ae76b52886ac28bfb51b6efb76806ea2919e97b7049ef056e3406ce0e0a2",
        ),
    ],
)
def test_should_bind_exact_stage_identity_when_position_has_no_arm_pair(
    stage: str, digest: str
) -> None:
    # Given: Literal field hashes independently derived with sorted compact JSON + SHA256.
    # When: the actual identity owner derives the sample id.
    # Then: it matches those bytes, without inventing arm/pair fields.
    assert derived_sample_id(_SCOPE, {"stage": stage, "ordinal": 0}) == "sample-" + digest


def test_should_preserve_arm_pair_identity_when_ordinal_exceeds_session_bound() -> None:
    # Given: A valid arm/pair warmup position under the 10,000-sample admission bound.
    position: JsonObject = {"arm": "warmup", "ordinal": 9999, "pair_index": None}
    expected = "sample-f33b66b6eebe960b09cc958b8c79e430bb691a81117a9727466ad039896b6166"
    # When: the actual identity owner derives the sample id.
    # Then: it retains the independently hashed arm/pair payload, not the session-stage limit.
    assert derived_sample_id(_SCOPE, position) == expected


@pytest.mark.parametrize(
    ("position", "expected_code", "expected_match"),
    [
        pytest.param(
            {"stage": "score", "ordinal": 0, "arm": "A"},
            "BENCH_SAMPLE_IDENTITY",
            "mixes identity domains",
            id="stage-with-arm",
        ),
        pytest.param(
            {"stage": "score", "ordinal": 0, "pair_index": None},
            "BENCH_SAMPLE_IDENTITY",
            "mixes identity domains",
            id="stage-with-pair-index",
        ),
        pytest.param(
            {"stage": "pilot", "ordinal": 0},
            "BENCH_SAMPLE_IDENTITY",
            "unknown session sample stage",
            id="unsupported-pilot-stage",
        ),
        pytest.param(
            {"stage": "warmup", "ordinal": 0},
            "BENCH_SAMPLE_IDENTITY",
            "unknown session sample stage",
            id="unknown-warmup-stage",
        ),
        pytest.param(
            {"stage": None, "ordinal": 0},
            "BENCH_SCHEMA_TYPE",
            "sample stage",
            id="null-stage",
        ),
        pytest.param(
            {"stage": "score"},
            "BENCH_SCHEMA_TYPE",
            "session sample ordinal",
            id="missing-stage-ordinal",
        ),
        pytest.param(
            {"stage": "score", "ordinal": True},
            "BENCH_SCHEMA_TYPE",
            "session sample ordinal",
            id="bool-stage-ordinal",
        ),
        pytest.param(
            {"stage": "score", "ordinal": -1},
            "BENCH_SCHEMA_TYPE",
            "session sample ordinal",
            id="negative-stage-ordinal",
        ),
        pytest.param(
            {"stage": "score", "ordinal": 4096},
            "BENCH_SCHEMA_TYPE",
            "session sample ordinal",
            id="overflow-stage-ordinal",
        ),
        pytest.param(
            {"stage": "score", "ordinal": "0"},
            "BENCH_SCHEMA_TYPE",
            "session sample ordinal",
            id="string-stage-ordinal",
        ),
        pytest.param(
            {"ordinal": 0},
            "BENCH_SAMPLE_IDENTITY",
            "lacks a pair index",
            id="missing-pair-index-without-arm",
        ),
        pytest.param(
            {"arm": "A", "ordinal": 0},
            "BENCH_SAMPLE_IDENTITY",
            "lacks a pair index",
            id="missing-pair-index-with-arm",
        ),
        pytest.param(
            {"arm": "A", "ordinal": 0, "pair_index": False},
            "BENCH_SCHEMA_TYPE",
            "sample pair index",
            id="bool-pair-index",
        ),
    ],
)
def test_should_refuse_position_when_identity_domains_are_mixed_or_malformed(
    position: JsonObject, expected_code: str, expected_match: str
) -> None:
    # Given: an invalid position, mixing identity domains, naming an unknown stage, or malformed.
    # When: it reaches the real identity owner, not a mocked formatter.
    with pytest.raises(BenchmarkError, match=expected_match) as failure:
        derived_sample_id(_SCOPE, position)
    # Then: the identity is refused with the exact error code and reason.
    assert failure.value.code == expected_code


def _queued_context(tmp_path: Path, store: FileStore, stage: str) -> MeasurementContext:
    """Use a real queued authored plan so the production cancellation guard stays active."""
    fake = forward_session_repository(tmp_path)
    plan = load_plan(fake.root, fake.plan)
    request, changed = store.add_job(plan, expected_revision=0, client_request_id="sample-position")
    assert changed
    context = _context(store)
    return replace(
        context,
        plan=replace(
            plan,
            report_kind="correctness" if stage == "correctness" else "benchmark",
            measurement_parameters=context.plan.measurement_parameters,
        ),
        cell=plan.cells[0],
        expected={**context.expected, "job_id": request["job_id"]},
    )


@pytest.mark.parametrize(
    "stage",
    [pytest.param(stage, id=stage) for stage in ("correctness", "calibration", "score")],
    ids=["correctness", "calibration", "score"],
)
def test_should_create_sample_when_production_collector_reaches_real_identity_owner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    # Given: Real queue, collector, cancellation, identity and create-once storage owners.
    with closing(FileStore(tmp_path / "state")) as store:
        context = _queued_context(tmp_path, store, stage)
        scope = {**_SCOPE, **context.expected}
        position: JsonObject = {"stage": stage, "ordinal": 0}
        sample = context.bundle / "samples" / derived_sample_id(scope, position)
        calls: list[Path] = []

        def stop_before_engine(
            _root: Path, storage: StorageContext, _work: SampleWork, invocation: SampleInvocation
        ) -> NoReturn:
            assert storage.directory == context.bundle
            calls.append(invocation.directory)
            assert invocation.directory == sample
            assert (sample / "outputs").is_dir()
            raise BenchmarkError("TEST_ONLY_PREPARATION_STOP", "reached actual preparation")

        # No real engine or score: stop only AFTER actual position identity and directory creation.
        monkeypatch.setattr(measurement_samples, "prepare_measurement_sample", stop_before_engine)
        monkeypatch.setattr(TimeBudgetCollector, "_room_for_session", lambda *_args: True)
        monkeypatch.setattr(
            TimeBudgetCollector, "_reserve", lambda *_args: {"file_count": 0, "byte_count": 0}
        )
        execute = partial(
            measurement_samples.run_measurement_sample, measure=stage != "correctness"
        )
        # When: Each production stage supplies its own position to the real sample execution owner.
        with pytest.raises(BenchmarkError, match="reached actual preparation"):
            if stage == "correctness":
                collect_time_budget_correctness(context, scope, execute)
            else:
                collector = TimeBudgetCollector(
                    context, scope, execute, lambda *_args: healthy_boundary()
                )
                collector._observe(stage, 0, CALIBRATION_COUNTS)
        # Then: The stage identity was usable, and preparation failure was not retried.
        assert calls == [sample]
        assert sorted(path.name for path in sample.parent.iterdir()) == [sample.name]
