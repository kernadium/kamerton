"""Cyclic train-session recipe parity, real-pipe execution, preflight, and resume tests."""

from std.collections import List
from std.sys import argv, exit
from std.testing import TestSuite, assert_equal

from kamerton_mojo.engine.model_forward_port import ForwardOutputCapture
from kamerton_mojo.runner.graph.graph_engine import ExecutionTarget
from kamerton_mojo.runner.optimizer.cpu_optimizer_ops import CpuOptimizerOps
from kamerton_mojo.runner.session.prepared_operation import (
    TrainSessionOperation,
)
from kamerton_mojo.runner.snapshot.snapshot_json import array, field, text
from kamerton_mojo.runner.train.train_request import ordinal_text
from tests.max_gpu.native.max_gpu_native_train_support import (
    _native_train_fixture,
)
from tests.ordinary.ordinary_cyclic_train_assertions_support import (
    admit_test_producer,
    exercise_staged_cyclic_session,
    make_producer_check_inputs,
    open_staged_cpu_train_session,
    parse_test_report,
    prepare_test_train_artifacts,
    report_error_message,
)
from tests.ordinary.ordinary_cyclic_train_pipe_support import (
    run_child_session_entrypoint,
    run_train_session_over_pipes,
)
from tests.ordinary.ordinary_cyclic_train_test_support import (
    CyclicTrainRecipe,
    build_cyclic_overflow_fixture,
    build_cyclic_train_fixture,
    build_downstream_resume_fixture,
    build_unrolled_train_fixture,
    cyclic_control_json,
)


def _exercise_cpu_cyclic_recipe[
    dtype: DType
](
    compute: String,
    recipe: CyclicTrainRecipe,
    first_chunk: Int,
    second_chunk: Int,
    tag: String,
) raises:
    var total_steps = first_chunk + second_chunk
    var cyclic = build_cyclic_train_fixture(
        compute,
        cyclic_control_json(total_steps),
        2,
        recipe,
        ExecutionTarget.cpu(),
    )
    var unrolled = build_unrolled_train_fixture(
        compute, total_steps, 2, recipe, ExecutionTarget.cpu()
    )
    var expected = prepare_test_train_artifacts(
        unrolled.request, unrolled.inputs, ExecutionTarget.cpu()
    )
    var session: TrainSessionOperation[CpuOptimizerOps[dtype]]
    try:
        session = open_staged_cpu_train_session[dtype](tag, cyclic, total_steps)
    except error:
        raise Error(tag + ":open_failed:" + error.message())
    exercise_staged_cyclic_session(
        session, cyclic.request, expected, first_chunk, second_chunk, tag
    )


def _assert_omit_all_defers_host_loss_readback() raises:
    var cyclic = build_cyclic_train_fixture(
        "fp32",
        cyclic_control_json(2),
        2,
        CyclicTrainRecipe.adamw32_mse,
        ExecutionTarget.cpu(),
    )
    var deferred_session: TrainSessionOperation[CpuOptimizerOps[DType.float32]]
    var eager_session: TrainSessionOperation[CpuOptimizerOps[DType.float32]]
    try:
        deferred_session = open_staged_cpu_train_session[DType.float32](
            "omit-all-deferred", cyclic, 2
        )
        eager_session = open_staged_cpu_train_session[DType.float32](
            "omit-all-eager", cyclic, 2
        )
    except error:
        raise Error("omit_all_setup_failed:" + error.message())
    var omitted_len: Int
    var retained_slot: Bool
    var deferred_bits: List[UInt64]
    var eager_bits: List[UInt64]
    try:
        var omitted_step = (
            deferred_session._train._trainer.execute_resident_train_step(
                deferred_session._train._context.pairs[0].authority,
                deferred_session._train._context.pairs[0].loss_input,
                "omit-all-probe",
                ForwardOutputCapture.omit_all(),
            )
        )
        var eager_step = (
            eager_session._train._trainer.execute_resident_train_step(
                eager_session._train._context.pairs[0].authority,
                eager_session._train._context.pairs[0].loss_input,
                "omit-all-probe",
                ForwardOutputCapture.omit(),
            )
        )
        omitted_len = len(omitted_step.loss_bits)
        retained_slot = Bool(deferred_session._train._trainer._last_loss)
        deferred_bits = (
            deferred_session._train._trainer.download_last_loss_bits()
        )
        eager_bits = eager_step.loss_bits.copy()
    except error:
        raise Error("omit_all_step_failed:" + error.message())
    assert_equal(omitted_len, 0)
    assert_equal(retained_slot, True)
    assert_equal(deferred_bits, eager_bits)


def test_should_match_unrolled_ordinary_train_when_cyclic_session_wraps_across_recipes() raises:
    # Given: K=2 distinct pairs wrapped across both odd (pair 0) and even (pair 1) counts.
    # When: Executed across FP32/BF16, AdamW32/HybridQ8, MSE/CE, all-frozen, and omit_all loss deferral.
    # Then: All 4 checkpoints, generations, pair identities, deferred loss, and producer admission match.
    _assert_omit_all_defers_host_loss_readback()
    _exercise_cpu_cyclic_recipe[DType.float32](
        "fp32", CyclicTrainRecipe.adamw32_mse, 2, 3, "cpu-fp32-adamw32-mse-p0"
    )
    _exercise_cpu_cyclic_recipe[DType.bfloat16](
        "bf16", CyclicTrainRecipe.adamw32_mse, 1, 3, "cpu-bf16-adamw32-mse-p1"
    )
    _exercise_cpu_cyclic_recipe[DType.float32](
        "fp32", CyclicTrainRecipe.adamw32_ce, 1, 3, "cpu-fp32-adamw32-ce-p1"
    )
    _exercise_cpu_cyclic_recipe[DType.bfloat16](
        "bf16", CyclicTrainRecipe.hybrid_q8_mse, 2, 3, "cpu-bf16-hybrid-q8-p0"
    )
    _exercise_cpu_cyclic_recipe[DType.float32](
        "fp32", CyclicTrainRecipe.all_frozen_mse, 1, 3, "cpu-fp32-frozen-p1"
    )


def test_should_publish_cyclic_checkpoint_and_resume_when_run_over_real_pipes() raises:
    # Given: Real run_session over POSIX pipes with K=2, L=5 and unrolled 5-step control.
    var cyclic = build_cyclic_train_fixture(
        "bf16",
        cyclic_control_json(5),
        2,
        CyclicTrainRecipe.adamw32_mse,
        ExecutionTarget.cpu(),
    )
    var unrolled = build_unrolled_train_fixture(
        "bf16",
        5,
        2,
        CyclicTrainRecipe.adamw32_mse,
        ExecutionTarget.cpu(),
    )
    var expected = prepare_test_train_artifacts(
        unrolled.request, unrolled.inputs, ExecutionTarget.cpu()
    )
    var cmds: List[String] = [
        '{"kind":"empty","sequence":1}',
        '{"kind":"run","sequence":2,"work_count":2}',
        '{"kind":"run","sequence":3,"work_count":3}',
        '{"kind":"finish","sequence":4}',
    ]
    # When: Real run_session runs OPEN -> EMPTY -> RUN(2) -> RUN(3) -> FINISH, then resumes step 6.
    var result = run_train_session_over_pipes("bf16-wrap5", cyclic, 5, cmds)
    # Then: All 5 wire frames, 4 outputs, zero mid-RUN/extra files, provenance, and step-6 resume match.
    assert_equal(result.exit_code, Int32(0), result.failure_message)
    assert_equal(result.wrote_before_finish, False)
    assert_equal(result.no_extra_output_files, True)
    assert_equal(len(result.frames), 5)
    assert_equal(len(result.output_bytes), 4)
    var expected_outputs = expected.outputs()
    for idx in range(4):
        assert_equal(
            result.output_bytes[idx],
            expected_outputs[idx].bytes(),
            "pipe_output_" + String(idx),
        )
    var report_bytes = result.report_bytes.value().copy()
    var parsed = parse_test_report(report_bytes)
    var step_count: Int
    var step_ordinal: String
    var after_count: String
    try:
        var steps = array(field(parsed.provenance, "train_steps"))
        step_count = len(steps)
        step_ordinal = text(field(steps[0], "step_ordinal"))
        after_count = text(
            field(
                field(field(parsed.provenance, "update_evidence"), "after"),
                "update_count",
            )
        )
    except error:
        raise Error("pipe_report_parse_failed:" + error.message())
    assert_equal(step_count, 1)
    assert_equal(step_ordinal, "00000000")
    assert_equal(after_count, "5")
    var resumed = build_downstream_resume_fixture(
        cyclic, result.output_bytes, report_bytes
    )
    var step6 = prepare_test_train_artifacts(
        resumed.request, resumed.inputs, ExecutionTarget.cpu()
    )
    var step6_count: String
    try:
        var step6_after = field(
            field(step6.provenance().value(), "update_evidence"), "after"
        )
        step6_count = text(field(step6_after, "update_count"))
    except error:
        raise Error("step6_provenance_failed:" + error.message())
    assert_equal(step6_count, "6")


def test_should_publish_positive_prefix_when_cyclic_finishes_early_and_refuse_non_cyclic() raises:
    # Given: Cyclic K=2, L=5 finished early on both pair 0 (1) and pair 1 (2, 4), plus non-cyclic K=2.
    var cyclic = build_cyclic_train_fixture(
        "fp32",
        cyclic_control_json(5),
        2,
        CyclicTrainRecipe.adamw32_mse,
        ExecutionTarget.cpu(),
    )
    # When: Running cyclic early finishes over pipes and probing non-cyclic early finish and OPEN 4097.
    for completed_target in [1, 2, 4]:
        var unrolled = build_unrolled_train_fixture(
            "fp32",
            completed_target,
            2,
            CyclicTrainRecipe.adamw32_mse,
            ExecutionTarget.cpu(),
        )
        var expected = prepare_test_train_artifacts(
            unrolled.request, unrolled.inputs, ExecutionTarget.cpu()
        )
        var cmds: List[String] = [
            '{"kind":"run","sequence":1,"work_count":'
            + String(completed_target)
            + "}",
            '{"kind":"finish","sequence":2}',
        ]
        var res = run_train_session_over_pipes(
            "early-" + String(completed_target), cyclic, 5, cmds
        )
        assert_equal(res.exit_code, Int32(0), res.failure_message)
        assert_equal(res.wrote_before_finish, False)
        assert_equal(res.no_extra_output_files, True)
        assert_equal(len(res.output_bytes), 4)
        var exp_out = expected.outputs()
        for idx in range(4):
            assert_equal(res.output_bytes[idx], exp_out[idx].bytes())
        var report_bytes = res.report_bytes.value().copy()
        var parsed = parse_test_report(report_bytes)
        var reported_ord: String
        try:
            reported_ord = text(
                field(
                    array(field(parsed.provenance, "train_steps"))[0],
                    "step_ordinal",
                )
            )
        except error:
            raise Error("early_ordinal_parse_failed:" + error.message())
        assert_equal(reported_ord, ordinal_text((completed_target - 1) % 2))
        var admitted_count = admit_test_producer(
            make_producer_check_inputs(res.output_bytes[0], report_bytes)
        )
        assert_equal(admitted_count, UInt64(completed_target))
    var zero_cmds: List[String] = ['{"kind":"finish","sequence":1}']
    var zero_res = run_train_session_over_pipes(
        "cyclic-zero-finish", cyclic, 5, zero_cmds
    )
    var non_cyclic = _native_train_fixture("fp32", False, True)
    var early_cmds: List[String] = [
        '{"kind":"run","sequence":1,"work_count":1}',
        '{"kind":"finish","sequence":2}',
    ]
    var early_res = run_train_session_over_pipes(
        "noncyclic-early", non_cyclic, 2, early_cmds
    )
    var over_open = run_train_session_over_pipes(
        "noncyclic-over4096", non_cyclic, 4097, List[String]()
    )
    # Then: Zero-step cyclic finish, non-cyclic early finish, and OPEN > 4096 refuse with zero outputs.
    assert_equal(zero_res.exit_code, Int32(2))
    assert_equal(
        zero_res.failure_message, "session_finish_requires_positive_work"
    )
    assert_equal(len(zero_res.output_bytes), 0)
    assert_equal(early_res.exit_code, Int32(2))
    assert_equal(
        early_res.failure_message, "session_finish_requires_complete_work"
    )
    assert_equal(len(early_res.output_bytes), 0)
    assert_equal(over_open.exit_code, Int32(2))
    assert_equal(over_open.failure_message, "session_open_schema_invalid")
    assert_equal(len(over_open.output_bytes), 0)


def test_should_refuse_before_tensor_io_when_control_fails_and_reject_overrun_or_overflow() raises:
    # Given: Cyclic fixtures with missing step_00000000_input, plus overrun and overflow fixtures.
    var bad_ctrl = build_cyclic_train_fixture(
        "fp32",
        '{"schema":"kamerton.train-sequence-control/v1","step_count":2,"step_count":2}',
        2,
        CyclicTrainRecipe.adamw32_mse,
        ExecutionTarget.cpu(),
    )
    var mismatch_ctrl = build_cyclic_train_fixture(
        "fp32",
        cyclic_control_json(4),
        2,
        CyclicTrainRecipe.adamw32_mse,
        ExecutionTarget.cpu(),
    )
    var overflow_fix = build_cyclic_overflow_fixture(
        "fp32", cyclic_control_json(3), ExecutionTarget.cpu()
    )
    var overrun_cmds: List[String] = [
        '{"kind":"run","sequence":1,"work_count":1}',
        '{"kind":"run","sequence":2,"work_count":4}',
    ]
    var ovf_cmds: List[String] = [
        '{"kind":"run","sequence":1,"work_count":1}',
        '{"kind":"run","sequence":2,"work_count":1}',
    ]
    # When: Executing preflight failures without step_00000000_input on disk, overrun, and overflow.
    var bad_res = run_train_session_over_pipes(
        "preflight-dupkey",
        bad_ctrl,
        2,
        List[String](),
        omit_input_role="step_00000000_input",
    )
    var mismatch_res = run_train_session_over_pipes(
        "preflight-limit-mismatch",
        mismatch_ctrl,
        5,
        List[String](),
        omit_input_role="step_00000000_input",
    )
    var overrun_res = run_train_session_over_pipes(
        "overrun", mismatch_ctrl, 4, overrun_cmds
    )
    var ovf_res = run_train_session_over_pipes(
        "overflow", overflow_fix, 3, ovf_cmds
    )
    var ovf_report = parse_test_report(ovf_res.report_bytes.value())
    var ovf_steps: Int
    try:
        ovf_steps = len(array(field(ovf_report.provenance, "train_steps")))
    except error:
        raise Error("overflow_provenance_parse_failed:" + error.message())
    # Then: Control errors win before tensor I/O, overrun fails with exit 2, and overflow with exit 3.
    assert_equal(bad_res.exit_code, Int32(2))
    assert_equal(len(bad_res.output_bytes), 0)
    assert_equal(
        report_error_message(bad_res.report_bytes.value()),
        "invalid_train_sequence_control",
    )
    assert_equal(mismatch_res.exit_code, Int32(2))
    assert_equal(len(mismatch_res.output_bytes), 0)
    assert_equal(
        report_error_message(mismatch_res.report_bytes.value()),
        "session_train_allowance_differs",
    )
    assert_equal(overrun_res.exit_code, Int32(2))
    assert_equal(overrun_res.failure_message, "session_work_exceeds_allowance")
    assert_equal(len(overrun_res.output_bytes), 0)
    assert_equal(ovf_res.exit_code, Int32(3))
    assert_equal(ovf_res.no_extra_output_files, True)
    assert_equal(len(ovf_res.output_bytes), 0)
    assert_equal(ovf_steps, 0)


def main() raises:
    var args = argv()
    if len(args) == 2 and String(args[1]) == "--run-child-session":
        exit(run_child_session_entrypoint())
    TestSuite.discover_tests[__functions_in_module()]().run()
