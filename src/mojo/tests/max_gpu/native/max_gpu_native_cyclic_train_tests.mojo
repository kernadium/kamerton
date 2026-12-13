"""MAX GPU cyclic train_sequence_control wrap-around and positive-prefix tests."""

from std.testing import TestSuite, assert_equal

from kamerton_mojo.engine._internal.max_gpu_optimizer_ops import (
    MaxGpuOptimizerOps,
)
from kamerton_mojo.runner.graph.graph_engine import ExecutionTarget
from kamerton_mojo.runner.graph.graph_preparation_types import (
    PreparedGraphArtifacts,
)
from kamerton_mojo.runner.session.prepared_operation import (
    TrainSessionOperation,
)
from kamerton_mojo.runner.train.train_preparation import prepare_train_artifacts
from tests.ordinary.ordinary_cyclic_train_assertions_support import (
    assert_cyclic_matches_unrolled,
    exercise_staged_cyclic_session,
    open_staged_gpu_train_session,
)
from tests.ordinary.ordinary_cyclic_train_pipe_support import (
    probe_train_control_preflight,
)
from tests.ordinary.ordinary_cyclic_train_test_support import (
    CyclicTrainRecipe,
    ascii_bytes,
    build_cyclic_train_fixture,
    build_unrolled_train_fixture,
    cyclic_control_json,
)


def _exercise_gpu_cyclic_wrap[
    dtype: DType
](
    compute: String,
    recipe: CyclicTrainRecipe,
    first_chunk: Int,
    second_chunk: Int,
    tag: String,
) raises:
    var total_steps = first_chunk + second_chunk
    var target = ExecutionTarget.max_gpu()
    var cyclic = build_cyclic_train_fixture(
        compute, cyclic_control_json(total_steps), 2, recipe, target
    )
    var unrolled = build_unrolled_train_fixture(
        compute, total_steps, 2, recipe, target
    )
    var expected: PreparedGraphArtifacts
    var session: TrainSessionOperation[MaxGpuOptimizerOps[dtype]]
    try:
        expected = prepare_train_artifacts(
            unrolled.request, unrolled.inputs, Optional(target)
        )
        session = open_staged_gpu_train_session[dtype](tag, cyclic, total_steps)
    except error:
        raise Error(tag + ":open_failed:" + error.message())
    exercise_staged_cyclic_session(
        session, cyclic.request, expected, first_chunk, second_chunk, tag
    )


def test_should_match_unrolled_max_gpu_train_when_cyclic_session_wraps_in_fp32_and_bf16() raises:
    # Given: K=2 distinct pairs wrapped across odd (pair 0) and even (pair 1) MAX GPU counts.
    # When: Executed in both FP32 and BF16 via shipping open_gpu_train_session.
    # Then: Post-run count/generation advance, all 4 checkpoints, loss, and producer match.
    _exercise_gpu_cyclic_wrap[DType.float32](
        "fp32", CyclicTrainRecipe.adamw32_mse, 2, 3, "max-gpu-fp32-adamw32-p0"
    )
    _exercise_gpu_cyclic_wrap[DType.bfloat16](
        "bf16", CyclicTrainRecipe.adamw32_mse, 1, 3, "max-gpu-bf16-adamw32-p1"
    )


def test_should_match_unrolled_max_gpu_hybrid_q8_train_when_cyclic_session_wraps() raises:
    # Given: K=2 distinct pairs with 64-element Q8 cohorts wrapped across 4 MAX GPU steps (pair 1).
    # When: Executed in BF16 via shipping open_gpu_train_session in cyclic session mode.
    # Then: Post-run count/generation advance, all 4 Q8 checkpoints, and provenance match unrolled train.
    _exercise_gpu_cyclic_wrap[DType.bfloat16](
        "bf16", CyclicTrainRecipe.hybrid_q8_mse, 1, 3, "max-gpu-bf16-q8-p1"
    )


def test_should_publish_max_gpu_positive_prefix_when_cyclic_session_finishes_early_or_mismatches_open() raises:
    # Given: A K=2, L=5 MAX GPU BF16 cyclic session finished early on pair 0 (1) and pair 1 (2).
    var target = ExecutionTarget.max_gpu()
    var cyclic = build_cyclic_train_fixture(
        "bf16",
        cyclic_control_json(5),
        2,
        CyclicTrainRecipe.adamw32_mse,
        target,
    )
    # When: Finishing after 1 or 2 steps via shipping open_gpu_train_session and probing mismatch.
    for completed_target in [1, 2]:
        var unrolled = build_unrolled_train_fixture(
            "bf16",
            completed_target,
            2,
            CyclicTrainRecipe.adamw32_mse,
            target,
        )
        var expected: PreparedGraphArtifacts
        var actual: PreparedGraphArtifacts
        var done_count: UInt64
        try:
            expected = prepare_train_artifacts(
                unrolled.request, unrolled.inputs, Optional(target)
            )
            var session = open_staged_gpu_train_session[DType.bfloat16](
                "max-gpu-early-" + String(completed_target), cyclic, 5
            )
            done_count = session.run(cyclic.request, completed_target)
            actual = session.finish(cyclic.request)
        except error:
            raise Error(
                "max-gpu-early-"
                + String(completed_target)
                + ":"
                + error.message()
            )
        assert_equal(done_count, UInt64(completed_target))
        assert_cyclic_matches_unrolled(
            cyclic.request,
            actual,
            expected,
            completed_target,
            (completed_target - 1) % 2,
            "max-gpu-early-" + String(completed_target),
        )
    var refusal_code, refusal_msg = probe_train_control_preflight(
        "gpu-mismatch",
        cyclic.request,
        ascii_bytes(cyclic_control_json(5)),
        4,
    )
    # Then: Mismatched control step_count vs OPEN work_limit refuses before tensor/GPU I/O as exit 2.
    assert_equal(refusal_code, Int32(2))
    assert_equal(refusal_msg, "session_train_allowance_differs")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
