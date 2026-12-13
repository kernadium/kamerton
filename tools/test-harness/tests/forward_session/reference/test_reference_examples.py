"""Above batch 1 the input repeats 251 distinct examples, answered once and checked row by row."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import numpy as np
import pytest
from kamerton_benchmark.forward_session.distinct_examples import (
    DESCRIPTOR_FIELD,
    DISTINCT_EXAMPLE_COUNT,
    repeated_rows,
)
from kamerton_benchmark.forward_session.reference_answer import load_reference_answer
from kamerton_benchmark.forward_session.reference_examples import (
    FORWARD_PRODUCER,
    _parallel_example_forwards,
    _worker_forward_slice,
    distinct_examples,
    examples_identity,
    require_repeated_input,
)
from kamerton_benchmark.forward_session.reference_weights import cached_weights
from kamerton_benchmark.forward_session.workload_profile import (
    load_workload_profile,
    materialize_workload_profile,
)
from kamerton_benchmark.jsonio import BenchmarkError, JsonObject, JsonValue, load_json, sha256_bytes
from kamerton_benchmark.storage.store import FileStore
from kamerton_canonical.configuration import (
    ModelConfiguration,
    WorkloadConfiguration,
    decode_initialization_input,
    initialization_input_bytes,
    model_sha256,
)
from kamerton_canonical.engine import (
    ForwardEvaluationRequest,
    ForwardNumericRequest,
    evaluate_forward,
    initialize_parameters,
)
from kamerton_canonical.runner.artifacts.artifact_records import stored_tensor_records
from kamerton_canonical.tensorpack import TensorRecord, encode_tensorpack

from .reference_support import (
    EXECUTION,
    SOURCE_ROOT,
    TINY_MODEL,
    cache_weights,
    check_result,
    compute_answers,
    initialized_weights,
    run_answer_command,
    weights_directory,
    workload,
    write_examples_plan,
)

# A batch above the example count, so rows 251 and later repeat earlier examples.
_BATCH = 600
_OUTPUT_WIDTH = int(str(TINY_MODEL["output_width"]))


def _object(value: JsonValue) -> JsonObject:
    assert isinstance(value, dict)
    return value


def _materialized(tmp_path: Path, batch: int) -> Path:
    """Network 1's prepared workload folder at this batch."""
    root = tmp_path / f"batch{batch}"
    name = Path(f"benchmarks/profiles/network-1-batch{batch}.json")
    (root / name).parent.mkdir(parents=True)
    shutil.copyfile(SOURCE_ROOT / name, root / name)
    (root / "build").mkdir()
    profile = load_workload_profile(root, name)
    store = FileStore(root / "build")
    reference = materialize_workload_profile(
        root, store, Path("build/operands"), profile, step_count=4
    )
    return root / Path(str(reference["path"])).parent


def _rows(path: Path) -> np.ndarray[tuple[int, int], np.dtype[np.float32]]:
    record = stored_tensor_records(path.read_bytes())[0]
    return np.frombuffer(record.payload, dtype="<f4").reshape(record.shape)


def test_should_repeat_the_distinct_examples_when_the_batch_exceeds_their_count(
    tmp_path: Path,
) -> None:
    # Given: network 1's workload prepared at batch 1024.
    # When: its input and its distinct examples are read back.
    folder = _materialized(tmp_path, 1024)
    rows, examples = _rows(folder / "input.tpk"), _rows(folder / "examples.tpk")

    # Then: row r holds example r mod 251, and the descriptor names the examples by checksum.
    order = np.arange(1024) % DISTINCT_EXAMPLE_COUNT
    assert examples.shape == (DISTINCT_EXAMPLE_COUNT, 32)
    assert np.array_equal(rows, examples[order])
    named = _object(load_json(folder / "descriptor.json", "descriptor")[DESCRIPTOR_FIELD])
    assert _object(named["input"])["path"] == "build/operands/examples.tpk"


def test_should_keep_the_single_stream_row_when_the_batch_is_1(tmp_path: Path) -> None:
    # Given: network 1's workload prepared at batch 1.
    # When: its folder is read back.
    folder = _materialized(tmp_path, 1)

    # Then: one input row, no examples file and no distinct-example rule.
    assert _rows(folder / "input.tpk").shape == (1, 32)
    assert not (folder / "examples.tpk").exists()
    assert DESCRIPTOR_FIELD not in load_json(folder / "descriptor.json", "descriptor")


def _answered(tmp_path: Path, batch: int) -> tuple[Path, JsonObject]:
    """A repository whose repeated-example plan has its answers stored; returns the result."""
    root = tmp_path / "repository"
    plan, _examples = write_examples_plan(root, batch)
    cache_weights(root, initialized_weights(root))
    return root, compute_answers(root, plan)


def _answer_output(root: Path) -> TensorRecord:
    data = workload(root)
    examples = distinct_examples(root, data)
    assert examples is not None
    weights = cached_weights(weights_directory(root), data)
    answer = load_reference_answer(
        root, examples_identity(root, data, EXECUTION, examples, weights)
    )
    assert answer is not None
    assert _object(answer.document["producers"])["forward"] == FORWARD_PRODUCER
    return answer.output


def test_should_answer_each_distinct_example_once_when_the_plan_repeats_them(
    tmp_path: Path,
) -> None:
    # Given: a plan at batch 600 whose input repeats 251 distinct examples.
    # When: its answers are computed.
    root, result = _answered(tmp_path, _BATCH)

    # Then: one answer holds one output row per example, computed one example at a time.
    rows = result["answers"]
    assert isinstance(rows, list) and len(rows) == 1
    assert _object(rows[0])["example_count"] == DISTINCT_EXAMPLE_COUNT
    assert _answer_output(root).shape == (DISTINCT_EXAMPLE_COUNT, _OUTPUT_WIDTH)


def test_should_reuse_the_example_answers_when_another_batch_repeats_the_same_examples(
    tmp_path: Path,
) -> None:
    # Given: answers stored for batch 600 of a network.
    root, _first = _answered(tmp_path, _BATCH)

    # When: a plan at batch 300 of the same network and examples asks for its answers.
    plan, _examples = write_examples_plan(root, 300)
    again = compute_answers(root, plan)

    # Then: nothing is recomputed: the answers do not depend on the batch.
    rows = again["answers"]
    assert isinstance(rows, list)
    assert [_object(row)["existing"] for row in rows] == [True]
    assert again["weights_load_elapsed_ns"] is None


def test_should_refuse_uncross_checked_example_reuse_when_cross_check_is_requested(
    tmp_path: Path,
) -> None:
    # Given: a batch>1 distinct-example answer built without --cross-check-initialization.
    root = tmp_path / "repository"
    plan, _examples = write_examples_plan(root, _BATCH)
    weights_digest = cache_weights(root, initialized_weights(root))
    first = compute_answers(root, plan)
    answer_rel = Path(str(_object(_object(_list_row(first))["answer"])["path"]))
    # When: --cross-check-initialization runs against that stale folder, then after deleting it.
    status, envelope = run_answer_command(root, plan, "--cross-check-initialization")
    shutil.rmtree(root / answer_rel.parent)
    rebuilt = compute_answers(root, plan, "--cross-check-initialization")
    reused = compute_answers(root, plan, "--cross-check-initialization")
    # Then: stale reuse is refused, rebuild records matched weights digest, and checked reuse works.
    assert status != 0
    errors = envelope["errors"]
    assert isinstance(errors, list) and errors
    first_error = _object(errors[0])
    assert first_error["code"] == "BENCH_REFERENCE_ANSWER"
    assert answer_rel.parent.as_posix() in str(first_error["message"])
    cross_check = _object(rebuilt["initialization_cross_check"])
    assert cross_check["status"] == "matched"
    assert cross_check["byte_count"] == weights_digest["byte_count"]
    assert cross_check["sha256"] == weights_digest["sha256"]
    assert _object(_list_row(reused))["existing"] is True
    assert _object(reused["initialization_cross_check"]) == cross_check


def test_should_record_weights_digest_when_cold_cache_synthesizes_with_cross_check(
    tmp_path: Path,
) -> None:
    # Given: a batch>1 plan on a cold weights cache (no engine weights cached yet).
    root = tmp_path / "repository"
    plan, _examples = write_examples_plan(root, _BATCH)
    # When: answers are computed with --cross-check-initialization from cold synthesis.
    result = compute_answers(root, plan, "--cross-check-initialization")
    # Then: the synthesized cross-check binds the exact cached weights byte_count and sha256.
    weights_digest = _object(result["weights"])
    cross_check = _object(result["initialization_cross_check"])
    assert cross_check["status"] == "matched"
    assert cross_check["byte_count"] == weights_digest["byte_count"]
    assert cross_check["sha256"] == weights_digest["sha256"]


def _list_row(result: JsonObject) -> JsonValue:
    rows = result["answers"]
    assert isinstance(rows, list) and len(rows) == 1
    return rows[0]


def _engine_output(reference: TensorRecord, moved_row: int | None) -> bytes:
    """The answer repeated to the batch, with one stored word moved by a step when asked."""
    repeated = repeated_rows(reference, _BATCH)
    words = np.frombuffer(repeated.payload, dtype="<u2").copy()
    if moved_row is not None:
        words[moved_row * _OUTPUT_WIDTH] += 1
    output = TensorRecord(
        name=repeated.name, dtype=repeated.dtype, shape=repeated.shape, payload=words.tobytes()
    )
    return encode_tensorpack((output,))


@pytest.mark.parametrize(
    ("moved_row", "differing"),
    [
        pytest.param(None, 0, id="every-row-matches"),
        pytest.param(500, 1, id="a-repeated-row-differs"),
    ],
)
def test_should_check_every_row_against_its_example_when_the_batch_repeats_examples(
    tmp_path: Path, moved_row: int | None, differing: int
) -> None:
    # Given: stored example answers and an engine output at batch 600, one row possibly moved.
    root, result = _answered(tmp_path, _BATCH)
    output = _engine_output(_answer_output(root), moved_row)

    # When: the published result is checked.
    record = check_result(root, tmp_path, [(4, output, _object(result["weights"]))])

    # Then: every row was compared with its own example's answer, and a moved row is found.
    rows = _object(record["rows"])
    assert rows["every_row_checked"] is True
    assert rows["rows_per_output"] == _BATCH
    assert record["compared_value_count"] == _BATCH * _OUTPUT_WIDTH
    comparisons = record["comparisons"]
    assert isinstance(comparisons, list)
    differences = _object(_object(comparisons[0])["differences"])
    assert differences["differing_element_count"] == differing


def test_should_refuse_an_input_when_it_is_not_the_repeated_examples(tmp_path: Path) -> None:
    # Given: a repeated-example plan and an input that is the examples, not repeated.
    root = tmp_path / "repository"
    write_examples_plan(root, _BATCH)
    examples = distinct_examples(root, workload(root))
    assert examples is not None
    unrepeated = encode_tensorpack((examples.record,))
    digest: JsonObject = {"byte_count": len(unrepeated), "sha256": sha256_bytes(unrepeated)}

    # When: the input is proved against the examples at batch 600.
    with pytest.raises(BenchmarkError) as refusal:
        require_repeated_input(examples, _BATCH, digest)

    # Then: it is refused, so no row is compared with another example's answer.
    assert refusal.value.code == "BENCH_REFERENCE_ANSWER"


def test_should_produce_identical_outputs_when_forwards_run_in_parallel() -> None:
    # Given: TINY_MODEL parameters and 4 example inputs.
    model = ModelConfiguration(
        block_count=int(str(TINY_MODEL["block_count"])),
        input_width=int(str(TINY_MODEL["input_width"])),
        intermediate_width=int(str(TINY_MODEL["intermediate_width"])),
        model_width=int(str(TINY_MODEL["model_width"])),
        output_bias=bool(TINY_MODEL["output_bias"]),
        output_width=int(str(TINY_MODEL["output_width"])),
        rms_epsilon=float(str(TINY_MODEL["rms_epsilon"])),
    )
    single = WorkloadConfiguration(batch_size=1, loss_identity=None)
    seed_payload = initialization_input_bytes(12345)
    init_input = decode_initialization_input(
        seed_payload,
        expected_byte_count=len(seed_payload),
        expected_sha256=sha256_bytes(seed_payload),
    )
    params = initialize_parameters(model, init_input)
    table = np.linspace(-1.0, 1.0, 4 * model.input_width, dtype=np.float32).reshape(
        4, model.input_width
    )
    request = ForwardEvaluationRequest(
        "reference_answer", model_sha256(model), ForwardNumericRequest("bf16", False), False
    )

    # When: evaluated sequentially and via parallel 2-worker forward under spawn context.
    sequential = [
        evaluate_forward(
            model, single, params, table[sample_index : sample_index + 1], request
        ).output
        for sample_index in range(table.shape[0])
    ]
    parallel = _parallel_example_forwards(model, params, table, request, max_workers=2)

    # Then: all outputs are bitwise identical.
    assert len(parallel) == len(sequential)
    for seq_out, par_out in zip(sequential, parallel, strict=True):
        assert np.array_equal(seq_out, par_out)
        assert seq_out.tobytes() == par_out.tobytes()


def test_should_refuse_when_worker_environment_control_differs_from_pinned(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: TINY_MODEL and modified environment control in worker.
    model = ModelConfiguration(
        block_count=int(str(TINY_MODEL["block_count"])),
        input_width=int(str(TINY_MODEL["input_width"])),
        intermediate_width=int(str(TINY_MODEL["intermediate_width"])),
        model_width=int(str(TINY_MODEL["model_width"])),
        output_bias=bool(TINY_MODEL["output_bias"]),
        output_width=int(str(TINY_MODEL["output_width"])),
        rms_epsilon=float(str(TINY_MODEL["rms_epsilon"])),
    )
    table = np.ones((2, model.input_width), dtype=np.float32)
    request = ForwardEvaluationRequest(
        "reference_answer", model_sha256(model), ForwardNumericRequest("bf16", False), False
    )
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "99")

    # When: _worker_forward_slice executes under modified environment controls.
    with pytest.raises(BenchmarkError) as refusal:
        _worker_forward_slice(model, {}, table, request)

    # Then: it refuses because environment differs from pinned control.
    assert refusal.value.code == "BENCH_REFERENCE_PROFILE"


def test_should_preserve_parent_environment_when_parallel_forwards_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: TINY_MODEL and an inherited OPENBLAS_NUM_THREADS="4" in parent process.
    model = ModelConfiguration(
        block_count=int(str(TINY_MODEL["block_count"])),
        input_width=int(str(TINY_MODEL["input_width"])),
        intermediate_width=int(str(TINY_MODEL["intermediate_width"])),
        model_width=int(str(TINY_MODEL["model_width"])),
        output_bias=bool(TINY_MODEL["output_bias"]),
        output_width=int(str(TINY_MODEL["output_width"])),
        rms_epsilon=float(str(TINY_MODEL["rms_epsilon"])),
    )
    seed_payload = initialization_input_bytes(0x123)
    init_input = decode_initialization_input(
        seed_payload,
        expected_byte_count=len(seed_payload),
        expected_sha256=sha256_bytes(seed_payload),
    )
    params = initialize_parameters(model, init_input)
    table = np.linspace(-1.0, 1.0, 4 * model.input_width, dtype=np.float32).reshape(
        4, model.input_width
    )
    request = ForwardEvaluationRequest(
        "reference_answer", model_sha256(model), ForwardNumericRequest("bf16", False), False
    )
    custom_threads = "4"
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", custom_threads)

    # When: parallel forwards run with 2 workers under spawn context.
    outputs = _parallel_example_forwards(model, params, table, request, max_workers=2)

    # Then: parallel outputs are produced, workers saw pinned "1" (did not raise BenchmarkError),
    # and parent environment retains OPENBLAS_NUM_THREADS="4".
    assert len(outputs) == table.shape[0]
    assert os.environ.get("OPENBLAS_NUM_THREADS") == custom_threads


def test_should_leave_zero_surviving_child_processes_when_parallel_forwards_run() -> None:
    # Given: TINY_MODEL and initialized parameters on multiple samples.
    model = ModelConfiguration(
        block_count=int(str(TINY_MODEL["block_count"])),
        input_width=int(str(TINY_MODEL["input_width"])),
        intermediate_width=int(str(TINY_MODEL["intermediate_width"])),
        model_width=int(str(TINY_MODEL["model_width"])),
        output_bias=bool(TINY_MODEL["output_bias"]),
        output_width=int(str(TINY_MODEL["output_width"])),
        rms_epsilon=float(str(TINY_MODEL["rms_epsilon"])),
    )
    seed_payload = initialization_input_bytes(0x456)
    init_input = decode_initialization_input(
        seed_payload,
        expected_byte_count=len(seed_payload),
        expected_sha256=sha256_bytes(seed_payload),
    )
    params = initialize_parameters(model, init_input)
    table = np.linspace(-1.0, 1.0, 6 * model.input_width, dtype=np.float32).reshape(
        6, model.input_width
    )
    request = ForwardEvaluationRequest(
        "reference_answer", model_sha256(model), ForwardNumericRequest("bf16", False), False
    )
    single = WorkloadConfiguration(batch_size=1, loss_identity=None)
    sequential_outputs = [
        evaluate_forward(
            model, single, params, table[sample_index : sample_index + 1], request
        ).output
        for sample_index in range(table.shape[0])
    ]

    # When: parallel forwards execute with 2 workers.
    parallel_outputs = _parallel_example_forwards(model, params, table, request, max_workers=2)

    # Then: scanning /proc for child processes shows zero surviving descendants of os.getpid().
    current_pid = os.getpid()
    survivors: list[int] = []
    for proc_entry in Path("/proc").iterdir():
        if not proc_entry.name.isdigit():
            continue
        stat_path = proc_entry / "stat"
        try:
            stat_content = stat_path.read_text(encoding="utf-8", errors="replace")
            after_comm = stat_content[stat_content.rfind(")") + 2 :]
            fields = after_comm.split()
            ppid = int(fields[1])
            if ppid == current_pid:
                survivors.append(int(proc_entry.name))
        except FileNotFoundError, ProcessLookupError, PermissionError, ValueError, IndexError:
            continue
    assert survivors == []

    # And: parallel outputs match sequential evaluation bit-for-bit.
    assert len(parallel_outputs) == len(sequential_outputs)
    for sample_index in range(len(sequential_outputs)):
        assert np.array_equal(parallel_outputs[sample_index], sequential_outputs[sample_index])
