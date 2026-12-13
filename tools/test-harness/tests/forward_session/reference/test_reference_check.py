"""Reference answers for prepared plans and the observation-only check of timed outputs."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
from kamerton_benchmark.cli import main
from kamerton_benchmark.forward_session import reference_check, reference_cli
from kamerton_benchmark.forward_session.reference_answer import (
    answer_identity,
    compute_reference_answers,
    load_reference_answer,
    projected_asset_bytes,
)
from kamerton_benchmark.forward_session.reference_check import (
    assess_result,
    judge_output,
    observe_reference_check,
    output_tolerance,
)
from kamerton_benchmark.forward_session.reference_record import check_path, load_reference_check
from kamerton_benchmark.forward_session.reference_weights import cached_weights, file_digest
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    sha256_bytes,
    validate_public_document,
)
from kamerton_benchmark.storage.store import FileStore
from kamerton_canonical.configuration import ModelConfiguration
from kamerton_canonical.diagnostics.elementary_envelope import (
    canonical_elementary_envelope_catalog,
)
from kamerton_canonical.diagnostics.tolerance_asset_records import GraphPhaseToleranceAsset
from kamerton_canonical.diagnostics.tolerance_resolution import (
    ResolvedEffectiveBounds,
    resolve_effective_absolute_bounds,
)
from kamerton_canonical.runner.artifacts.artifact_records import stored_tensor_records

from .reference_support import (
    BATCH,
    TINY_MODEL,
    answer_output,
    answer_weights,
    answered_root,
    cache_weights,
    check_result,
    compute_answers,
    initialized_weights,
    moved_word,
    run_answer_command,
    stored_answer,
    weights_directory,
    workload,
    write_plan,
    write_registered_case_plan,
    write_result,
)

_ROOT = Path(__file__).resolve().parents[5]

# Each output holds batch rows of output_width values.
_VALUES = BATCH * int(str(TINY_MODEL["output_width"]))
_UNRESOLVED = "tolerance_no_evidence:unresolved_elementary_function_envelope"


def _object(value: JsonValue) -> JsonObject:
    assert isinstance(value, dict)
    return value


def _list(value: JsonValue) -> list[JsonValue]:
    assert isinstance(value, list)
    return value


def _resolution_without_requirements(asset: GraphPhaseToleranceAsset) -> ResolvedEffectiveBounds:
    """The judge's resolution of the asset's floors with its elementary-route requirements aside."""
    resolution = resolve_effective_absolute_bounds(
        concrete_absolute_floors={
            row.comparison_id: row.concrete_absolute_floor for row in asset.comparisons
        },
        requirements=(),
        bindings=(),
        catalog=canonical_elementary_envelope_catalog(),
    )
    assert isinstance(resolution, ResolvedEffectiveBounds)
    return resolution


def _differences(record: JsonObject) -> list[JsonObject]:
    rows = record["comparisons"]
    assert isinstance(rows, list)
    return [_object(_object(row)["differences"]) for row in rows]


def test_should_match_its_own_initialization_to_the_cached_weights_when_asked_to_cross_check(
    tmp_path: Path,
) -> None:
    # Given: the registered 2a BF16 case's plan, with its stored initial weights in the cache.
    root = tmp_path / "repository"
    plan, stored_weights = write_registered_case_plan(root)
    cache_weights(root, stored_weights)

    # When: the same answer is requested twice with the optional initialization check.
    result = compute_answers(root, plan, "--cross-check-initialization")
    reused = compute_answers(root, plan, "--cross-check-initialization")

    # Then: the answer used exactly those bytes, and the reference's own seeded init agrees.
    assert answer_weights(root)["sha256"] == sha256_bytes(stored_weights)
    cross_check = _object(result["initialization_cross_check"])
    assert cross_check["status"] == "matched"
    assert cross_check["byte_count"] == len(stored_weights)
    assert cross_check["sha256"] == sha256_bytes(stored_weights)
    assert [_object(row)["existing"] for row in _list(reused["answers"])] == [True]
    assert reused["initialization_cross_check"] == cross_check


def test_should_refuse_uncross_checked_reuse_when_cross_check_is_requested(
    tmp_path: Path,
) -> None:
    # Given: a batch-1 answer previously computed without --cross-check-initialization.
    root = tmp_path / "repository"
    plan, stored_weights = write_registered_case_plan(root)
    cache_weights(root, stored_weights)
    compute_answers(root, plan)

    # When: answers are requested again with cross_check=True before removing the stale folder.
    with pytest.raises(BenchmarkError) as refusal:
        compute_reference_answers(root, plan, weights_directory(root), cross_check=True)

    # Then: reuse is refused with the folder to delete rather than silently skipping the check.
    assert refusal.value.code == "BENCH_REFERENCE_ANSWER"
    assert "build/benchmark/reference-answers/" in str(refusal.value)
    assert "--cross-check-initialization" in str(refusal.value)


def test_should_answer_from_the_cached_engine_weights_when_no_cross_check_is_asked(
    tmp_path: Path,
) -> None:
    # Given: a plan whose network's engine weights are in the cache.
    # When: its answer is computed with the default options.
    root, _plan = answered_root(tmp_path)

    # Then: the answer names the cached file's digest and no initialization was run.
    answer = stored_answer(root)
    weights = cached_weights(weights_directory(root), workload(root))
    assert file_digest(answer["parameters"]) == weights == _object(answer["identity"])["weights"]
    assert answer["initialization_cross_check"] is None


def test_should_reuse_stored_answers_when_the_same_inputs_are_asked_again(tmp_path: Path) -> None:
    # Given: a plan whose answer is already stored.
    root, plan = answered_root(tmp_path)

    # When: the answers are asked for again.
    again = compute_reference_answers(root, plan, weights_directory(root))

    # Then: nothing is recomputed; the stored answer is reported with no weights read.
    assert again["weights_load_elapsed_ns"] is None
    answers = again["answers"]
    assert isinstance(answers, list)
    assert [_object(row)["existing"] for row in answers] == [True]


def test_should_store_one_answer_per_input_when_the_session_cycles_inputs(tmp_path: Path) -> None:
    # Given: a plan whose forwards cycle through two distinct inputs.
    root = tmp_path / "repository"
    plan = write_plan(root, input_count=2)
    cache_weights(root, initialized_weights(root))

    # When: its answers are computed.
    result = compute_answers(root, plan)

    # Then: each input has its own answer, all from one read of the same weights.
    answers, stored_inputs = result["answers"], (0, 1)
    assert isinstance(answers, list) and len(answers) == len(stored_inputs)
    assert stored_answer(root, 0)["parameters"] == stored_answer(root, 1)["parameters"]
    assert stored_answer(root, 0)["output"] != stored_answer(root, 1)["output"]


@pytest.mark.parametrize(
    ("steps", "differing", "ulps"),
    [
        pytest.param(0, 0, 0, id="identical-output"),
        pytest.param(1, 1, 1, id="one-word-one-step"),
        pytest.param(3, 1, 3, id="one-word-three-steps"),
    ],
)
def test_should_measure_differences_in_stored_steps_when_the_engine_output_moves(
    tmp_path: Path, steps: int, differing: int, ulps: int
) -> None:
    # Given: stored answers and a timed session whose output is the answer moved by steps.
    root, _plan = answered_root(tmp_path)
    output = moved_word(answer_output(root), steps)

    # When: the published result is checked.
    record = check_result(root, tmp_path, [(4, output, answer_weights(root))])

    # Then: every value is compared, and TOL-001 resolves no tolerance for the output.
    differences = _differences(record)[0]
    assert record["compared_value_count"] == _VALUES == differences["element_count"]
    assert (differences["differing_element_count"], differences["maximum_ulp_distance"]) == (
        differing,
        ulps,
    )
    assert (record["outcome"], record["reason"]) == ("not_assessed", _UNRESOLVED)


def test_should_not_compare_outputs_when_engine_weights_differ(tmp_path: Path) -> None:
    # Given: a session whose requests named weights other than the reference initialization.
    root, _plan = answered_root(tmp_path)
    other = {**answer_weights(root), "sha256": "0" * 64}

    # When: the result is checked.
    record = check_result(root, tmp_path, [(4, answer_output(root), other)])

    # Then: no value is compared and the reason names the weights.
    assert record["compared_value_count"] == 0
    assert record["reason"] == "engine_weights_differ_from_reference_weights"


@pytest.mark.parametrize(
    ("outputs", "differs"),
    [
        pytest.param((0, 1), False, id="each-session-against-its-final-input"),
        pytest.param((1, 0), True, id="outputs-swapped-between-inputs"),
    ],
)
def test_should_compare_each_session_with_its_final_input_when_inputs_cycle(
    tmp_path: Path, outputs: tuple[int, int], differs: bool
) -> None:
    # Given: two inputs and sessions ending on ordinal 0 (3 forwards) and ordinal 1 (4 forwards).
    root, _plan = answered_root(tmp_path, input_count=2)
    first, second = (answer_output(root, index) for index in outputs)

    # When: the result is checked.
    record = check_result(
        root, tmp_path, [(3, first, answer_weights(root)), (4, second, answer_weights(root))]
    )

    # Then: both inputs are compared, and only swapped outputs differ.
    assert record["compared_value_count"] == 2 * _VALUES
    assert any(row["differing_element_count"] for row in _differences(record)) is differs


def test_should_record_nothing_when_no_answer_is_stored(tmp_path: Path) -> None:
    # Given: a published result whose plan has no stored reference answer.
    root = tmp_path / "repository"
    write_plan(root)
    weights: JsonObject = {"byte_count": 1, "sha256": "0" * 64}

    # When: the result is assessed.
    bundle = write_result(tmp_path / "state", root, [(4, b"output", weights)])

    # Then: there is no record to keep, rather than a guessed one.
    assert assess_result(root, bundle) is None


@pytest.mark.parametrize(
    ("steps", "passed"),
    [
        pytest.param(0, True, id="identical-within"),
        # 128 steps per binade: 12288 steps scale the first value by 2**96, past any floor.
        pytest.param(12288, False, id="far-outside"),
    ],
)
def test_should_return_the_judge_verdict_when_the_judge_resolves_a_floor(
    tmp_path: Path, steps: int, passed: bool
) -> None:
    # Given: the judge's own resolution of the answer's floors with its open elementary-route
    # requirements set aside, the one case in which it resolves a forward-output floor.
    root, _plan = answered_root(tmp_path)
    answer = load_reference_answer(root, _object(stored_answer(root)["identity"]))
    assert answer is not None and answer.asset is not None
    resolution = _resolution_without_requirements(answer.asset)
    engine = stored_tensor_records(moved_word(answer_output(root), steps))[0]

    # When: the output is judged.
    verdict = judge_output(answer.asset, resolution, answer.output, engine)

    # Then: the canonical comparator decides inside or outside the floor.
    assert verdict["passed"] is passed


def test_should_record_a_failed_check_without_raising_when_an_answer_is_corrupt(
    tmp_path: Path,
) -> None:
    # Given: a published result whose stored answer output was changed after it was written.
    root, _plan = answered_root(tmp_path)
    output = answer_output(root)
    write_result(tmp_path / "state", root, [(4, output, answer_weights(root))])
    name = str(_object(stored_answer(root)["output"])["path"])
    folder = next((root / "build/benchmark/reference-answers").iterdir())
    (folder / name).write_bytes(output + b"\0")
    store = FileStore(tmp_path / "state")
    bundle = store.root / "results/job-reference/tiny-forward-session/result-tiny"

    # When: the run observes the check after publication.
    observe_reference_check(root, store, bundle)

    # Then: the retained record names the failure; the run itself is not failed.
    record = load_reference_check(bundle)
    assert record is not None
    assert (record["outcome"], record["reason"]) == ("not_assessed", "reference_check_failed")
    assert check_path(bundle).exists()


def _judge_that_resolves(monkeypatch: pytest.MonkeyPatch, root: Path) -> None:
    """Let the judge resolve the output floor, as with the elementary-route requirements aside.

    The stored answers' own tolerance asset leaves those requirements open at this batch, so the
    command's real outcome is "not assessed"; the cases that need a verdict resolve the floors.
    Resolving them here is the only way a test reaches "outside the tolerance": a real asset
    cannot, until the requirements are bound to an engine's routes.
    """
    answer = load_reference_answer(root, _object(stored_answer(root)["identity"]))
    assert answer is not None and answer.asset is not None
    resolution = _resolution_without_requirements(answer.asset)
    monkeypatch.setattr(reference_check, "resolve_output_tolerance", lambda _asset: resolution)


def _check_by_command(
    root: Path, steps: int, capsys: pytest.CaptureFixture[str]
) -> tuple[int, JsonObject, Path]:
    """Publish a result whose output moved by steps, check it by the command, read the envelope."""
    output = moved_word(answer_output(root), steps)
    bundle = write_result(root / "build/benchmark", root, [(4, output, answer_weights(root))])
    checked = main(
        ["reference-check", "--bundle", str(bundle), "--repository-root", str(root), "--json"]
    )
    return checked, _object(json.loads(capsys.readouterr().out)), bundle


def test_should_succeed_through_the_command_line_when_the_output_is_within_the_tolerance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: a published result whose output equals the stored answer, and a judge that resolves.
    root, _plan = answered_root(tmp_path)
    _judge_that_resolves(monkeypatch, root)

    # When: the published result is checked by the command.
    checked, envelope, bundle = _check_by_command(root, 0, capsys)

    # Then: the command succeeds and the record beside the result is bound to it.
    record = load_reference_check(bundle)
    assert checked == 0 and envelope["status"] == "success"
    assert record is not None and record["compared_value_count"] == _VALUES
    assert record["outcome"] == "within_tolerance"


def _assert_failed_check(
    envelope: JsonObject, bundle: Path, code: str, outcome: str, checked: int
) -> None:
    """The command failed with this code, and the record beside the result states the outcome."""
    error = _object(_list(envelope["errors"])[0])
    record = load_reference_check(bundle)
    assert checked == 1 and (envelope["status"], envelope["data"]) == ("error", None)
    assert error["code"] == code
    assert record is not None and record["outcome"] == outcome
    assert record["compared_value_count"] == _VALUES


def test_should_fail_the_command_and_keep_the_record_when_the_output_is_outside_the_tolerance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: an output far from the stored answer, under a judge that resolves the floor.
    root, _plan = answered_root(tmp_path)
    _judge_that_resolves(monkeypatch, root)

    # When: the published result is checked by the command.
    checked, envelope, bundle = _check_by_command(root, 12288, capsys)

    # Then: the command fails with its own code for that outcome, and the record is kept.
    _assert_failed_check(
        envelope, bundle, "BENCH_REFERENCE_OUTSIDE_TOLERANCE", "outside_tolerance", checked
    )


def test_should_fail_the_command_and_keep_the_record_when_no_tolerance_judges_the_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: stored answers whose own asset leaves the elementary-route requirements open, so the
    # judge resolves nothing for an output that equals the answer.
    root, _plan = answered_root(tmp_path)

    # When: the published result is checked by the command.
    checked, envelope, bundle = _check_by_command(root, 0, capsys)

    # Then: the command fails with its own code for that outcome, and the record is kept.
    _assert_failed_check(envelope, bundle, "BENCH_REFERENCE_NOT_ASSESSED", "not_assessed", checked)


def test_should_name_the_reason_when_no_tolerance_judges_the_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: stored answers whose tolerance asset leaves the elementary-route requirements open.
    root, _plan = answered_root(tmp_path)

    # When: the published result is checked by the command.
    _checked, envelope, _bundle = _check_by_command(root, 0, capsys)

    # Then: the message names why nothing judged the output.
    error = _object(_list(envelope["errors"])[0])
    assert _UNRESOLVED in str(error["message"])


@pytest.mark.parametrize(
    "outcome",
    [
        pytest.param("outside_tolerance", id="outside"),
        pytest.param("not_assessed", id="not-assessed"),
        pytest.param("no_evidence", id="no-evidence"),
    ],
)
def test_should_refuse_a_success_envelope_when_the_outcome_is_not_within_the_tolerance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    outcome: str,
) -> None:
    # Given: the success envelope of a check that passed, which the schema admits.
    root, _plan = answered_root(tmp_path)
    _judge_that_resolves(monkeypatch, root)
    _checked, envelope, _bundle = _check_by_command(root, 0, capsys)
    validate_public_document(_ROOT, "command-envelope.schema.json", envelope)

    # When: its record states any other outcome.
    _object(_object(envelope["data"])["record"])["outcome"] = outcome

    # Then: the published schema does not admit it as a success.
    with pytest.raises(BenchmarkError):
        validate_public_document(_ROOT, "command-envelope.schema.json", envelope)


def test_should_name_the_outcome_when_a_record_states_one_the_command_does_not_know() -> None:
    # Given: a check record whose outcome is none of the four the check can state.
    record: JsonObject = {"outcome": "unknown", "reason": None, "compared_value_count": 0}

    # When: the command forms its refusal for it.
    # Then: it stops with the outcome named, not with an unrelated lookup error.
    with pytest.raises(BenchmarkError, match="outcome 'unknown'"):
        reference_cli.reference_check_refusal(reference_check, record)


def _as_correctness_result(bundle: Path) -> Path:
    """The same bundle as a correctness result: no scored timed session, as such runs publish."""
    report = _object(json.loads((bundle / "report.json").read_bytes()))
    report.update(report_kind="correctness", scored_observations=[])
    (bundle / "report.json").write_bytes(canonical_json_bytes(report))
    return bundle


@pytest.mark.parametrize(
    ("correctness", "reason", "words"),
    [
        pytest.param(
            False,
            "no_reference_answer_for_this_plan",
            "not checked: no reference answer for this plan",
            id="timed-result-without-answer",
        ),
        pytest.param(
            True,
            "no_timed_session_output",
            "not checked: the result has no timed forward-session output",
            id="correctness-result-with-answer",
        ),
    ],
)
def test_should_fail_the_command_when_the_check_compares_no_value(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    correctness: bool,
    reason: str,
    words: str,
) -> None:
    # Given: a published result whose check can compare nothing: a timed result whose plan has no
    # stored answer, or a correctness result, which has no timed session output, beside an answer
    root, _plan = answered_root(tmp_path) if correctness else (tmp_path / "repository", None)
    if not correctness:
        write_plan(root)
    weights: JsonObject = (
        answer_weights(root) if correctness else {"byte_count": 1, "sha256": "0" * 64}
    )
    output = answer_output(root) if correctness else b"engine output"
    bundle = write_result(root / "build/benchmark", root, [(4, output, weights)])
    if correctness:
        _as_correctness_result(bundle)

    # When: the published result is checked by the command.
    checked = main(
        ["reference-check", "--bundle", str(bundle), "--repository-root", str(root), "--json"]
    )
    envelope = _object(json.loads(capsys.readouterr().out))

    # Then: the command fails with the reason, since nothing was compared, and keeps nothing.
    error = _object(_list(envelope["errors"])[0])
    assert checked == 1
    assert (envelope["status"], envelope["data"]) == ("error", None)
    assert error["code"] == "BENCH_REFERENCE_NO_EVIDENCE"
    assert error["message"] == (
        f"{words} ({reason}): no value was compared, so the check does not pass"
    )
    assert not check_path(bundle).exists()


def test_should_refuse_answers_when_not_under_the_reference_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a prepared plan and a process without the pinned OpenBLAS settings.
    root = tmp_path / "repository"
    plan = write_plan(root)
    cache_weights(root, initialized_weights(root))
    monkeypatch.delenv("OPENBLAS_CORETYPE", raising=False)

    # When: answers are asked for in this process.
    with pytest.raises(BenchmarkError) as refusal:
        compute_reference_answers(root, plan, weights_directory(root))

    # Then: nothing is computed or stored under a different profile.
    assert refusal.value.code == "BENCH_REFERENCE_PROFILE"
    assert not (root / "build/benchmark/reference-answers").exists()


@pytest.mark.parametrize(
    ("compute", "storage", "mode"),
    [
        pytest.param("bf16", "bf16", "bf16", id="bf16-stores"),
        pytest.param("fp32", "fp32", "fp32", id="fp32-stores"),
        pytest.param("bf16", "fp32", None, id="mixed-refused"),
    ],
)
def test_should_name_the_store_type_in_the_answer_identity_when_a_run_declares_it(
    tmp_path: Path, compute: str, storage: str, mode: str | None
) -> None:
    # Given: a prepared plan and a run declaring its compute and storage types.
    root = tmp_path / "repository"
    write_plan(root)
    data = workload(root)
    execution: JsonObject = {"compute_dtype": compute, "storage_dtype": storage}
    member = _object(_object(_list(data["steps"])[0])["input"])
    weights: JsonObject = {"byte_count": 1, "sha256": "0" * 64}

    # When: the answer identity is derived.
    if mode is None:
        with pytest.raises(BenchmarkError):
            answer_identity(root, data, execution, member, weights)
        return
    identity = answer_identity(root, data, execution, member, weights)

    # Then: each store type has its own answer, bound to its weights, profile and source.
    assert (identity["numeric_mode"], identity["weights"]) == (mode, weights)
    assert _object(identity["reference_profile"])["canonical_numerics_id"]
    assert _object(identity["reference_source"])["package"] == "kamerton_canonical"


def test_should_refuse_answers_when_no_engine_weights_are_cached(tmp_path: Path) -> None:
    # Given: a prepared plan whose network has not run, so no engine weights are cached.
    root = tmp_path / "repository"
    plan = write_plan(root)

    # When: answers are asked for.
    with pytest.raises(BenchmarkError) as refusal:
        compute_reference_answers(root, plan, weights_directory(root))

    # Then: the reference does not substitute its own initialization.
    assert refusal.value.code == "BENCH_REFERENCE_WEIGHTS"


def test_should_refuse_answers_when_cached_weights_bytes_changed(tmp_path: Path) -> None:
    # Given: a cached weights file whose bytes changed after it was cached.
    root = tmp_path / "repository"
    plan = write_plan(root)
    digest = cache_weights(root, initialized_weights(root))
    cached = weights_directory(root) / f"{digest['sha256']}.tpk"
    cached.write_bytes(cached.read_bytes()[:-1] + b"\0")

    # When: answers are asked for under the reference profile.
    status, envelope = run_answer_command(root, plan)

    # Then: the checksum refuses the file and nothing is stored.
    assert status != 0
    assert _object(_list(envelope["errors"])[0])["code"] == "BENCH_REFERENCE_WEIGHTS"
    assert not (root / "build/benchmark/reference-answers").exists()


def test_should_cache_each_weights_digest_once_when_sessions_prepare_it(tmp_path: Path) -> None:
    # Given: two timed sessions whose preparations wrote the same engine weights.
    root = tmp_path / "repository"
    write_plan(root)
    payload = initialized_weights(root)

    # When: each run keeps its weights before disposal.
    first = cache_weights(root, payload)
    written = (weights_directory(root) / f"{first['sha256']}.tpk").stat().st_mtime_ns
    second = cache_weights(root, payload)

    # Then: one file per digest is kept, written once, with its network and seed.
    assert first == second
    assert sorted(path.suffix for path in weights_directory(root).iterdir()) == [".json", ".tpk"]
    assert (weights_directory(root) / f"{first['sha256']}.tpk").stat().st_mtime_ns == written


@pytest.mark.parametrize(
    ("selected", "chosen"),
    [
        pytest.param(None, None, id="no-choice-refused"),
        pytest.param(1, 1, id="choice-taken"),
    ],
)
def test_should_require_a_choice_when_engines_cached_different_weights(
    tmp_path: Path, selected: int | None, chosen: int | None
) -> None:
    # Given: two different weights files cached for the same network and seed.
    root = tmp_path / "repository"
    write_plan(root)
    payload = initialized_weights(root)
    digests = [cache_weights(root, payload), cache_weights(root, payload + b"\0")]
    choice = None if selected is None else str(digests[selected]["sha256"])

    # When: the weights for the plan are looked up.
    if chosen is None:
        with pytest.raises(BenchmarkError):
            cached_weights(weights_directory(root), workload(root), choice)
        return
    found = cached_weights(weights_directory(root), workload(root), choice)

    # Then: only an explicit choice selects between engines that disagreed.
    assert found == digests[chosen]


def _network(model_width: int, intermediate_width: int, block_count: int) -> ModelConfiguration:
    return ModelConfiguration(
        input_width=32,
        model_width=model_width,
        intermediate_width=intermediate_width,
        block_count=block_count,
        output_width=1,
        output_bias=False,
        rms_epsilon=9.999999974752427e-7,
    )


@pytest.mark.parametrize(
    ("network", "batch", "traced"),
    [
        pytest.param((768, 2048, 16), 17, True, id="network-2-batch17"),
        pytest.param((768, 2048, 16), 18, False, id="network-2-batch18"),
        pytest.param((512, 1376, 4), 103, True, id="network-1-batch103"),
        pytest.param((512, 1376, 4), 104, False, id="network-1-batch104"),
        pytest.param((768, 2048, 16), 16_384, False, id="network-2-batch16384"),
    ],
)
def test_should_trace_only_assets_within_their_bound_when_the_batch_grows(
    network: tuple[int, int, int], batch: int, traced: bool
) -> None:
    # Given: a frozen network's dimensions and a batch size.
    model = _network(*network)

    # When: the answer's forward asset size is projected before any forward runs.
    projected = projected_asset_bytes(model, batch)

    # Then: only an asset within the 256 MiB bound is derived.
    assert (projected <= 256 << 20) is traced


def test_should_report_no_tolerance_at_this_batch_when_the_answer_kept_no_asset(
    tmp_path: Path,
) -> None:
    # Given: a stored answer whose batch was too large to keep its forward asset.
    root, _plan = answered_root(tmp_path)
    answer = load_reference_answer(root, _object(stored_answer(root)["identity"]))
    assert answer is not None
    untraced = replace(answer, asset=None)

    # When: the engine's identical output is judged.
    tolerance = output_tolerance(untraced, answer.output)

    # Then: TOL-001 gives no tolerance, and says why.
    assert tolerance["status"] == "no_evidence"
    assert tolerance["reason_id"] == "tolerance_asset_not_derived_at_this_batch"
