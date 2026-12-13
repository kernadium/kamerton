"""Real train sequence, chain admission, atomic failure and numeric report cases."""

from std.collections import (
    List,
)
from std.testing import (
    assert_equal,
)
from kamerton_mojo.runner.dispatch.dispatch_types import (
    RunnerInputPayload,
)
from kamerton_mojo.runner.native.native_files import (
    read_file,
)
from kamerton_mojo.runner.types import (
    ArtifactReference,
    EngineRequest,
)
from tests.runner.runner_graph_snapshot_tests import (
    _canonical,
    _field,
)
from kamerton_mojo.runner.snapshot.snapshot_json import (
    array,
)
from kamerton_mojo.runner.parameter.parameter_producer_admission import (
    admit_parameter_producer,
)
from tests.optimizer.state.optimizer_state_load_support import (
    _hash,
)
from tests.native.native_process_support import (
    _context,
    _read,
    _report,
    _process,
)
from tests.native.native_resume_training_support import (
    _resume_training_fixture,
)
from tests.native.native_train_fixture_support import (
    _train_fixture,
    _train_steps,
)


def _assert_actual_train_producer_chain(
    directory: String,
    request: EngineRequest,
) raises:
    var producer_inputs = List[RunnerInputPayload]()
    for reference in request.inputs():
        producer_inputs.append(
            RunnerInputPayload(
                reference, _read(directory + "/" + reference.path())
            )
        )
    var report_bytes = _read(directory + "/outputs/report.json")
    producer_inputs.append(
        RunnerInputPayload(
            ArtifactReference(
                "parameter_state_report",
                "kamerton:engine_protocol:1.0",
                "application/json",
                "outputs/report.json",
                String(len(report_bytes)),
                _hash(report_bytes),
            ),
            report_bytes^,
        )
    )
    # Producer admission reads the complete real train step chain, not a fabricated future-generation hint.
    var next_parameters = _read(directory + "/outputs/next_parameters.stpk")
    var authority_inputs = List[RunnerInputPayload]()
    authority_inputs.append(
        RunnerInputPayload(
            ArtifactReference(
                "parameters",
                "kamerton:tensorpack:1.0",
                "application/vnd.kamerton.tensorpack.v1",
                "outputs/next_parameters.stpk",
                String(len(next_parameters)),
                _hash(next_parameters),
            ),
            next_parameters^,
        )
    )
    authority_inputs.append(producer_inputs[len(producer_inputs) - 1].copy())
    var admitted_count: UInt64
    try:
        var admitted = admit_parameter_producer(authority_inputs)
        admitted_count = admitted.update_count.value()
    except _:
        raise Error("native_actual_train_producer_chain_admission_failed")
    assert_equal(admitted_count, UInt64(2))


def _exercise_native_match_two_isolated_updates_when_scrambled_train_pairs_execute_in_numeric_order() raises:
    # Given: Identical native initial state and two paired steps in reverse transport array order.
    var context = _context()
    var directory = context[1] + "/train-two-step"
    var request = _train_fixture(directory)
    var isolated_directory = directory + "/isolated"
    var isolated = _resume_training_fixture(isolated_directory)
    assert_equal(
        _process(
            context[0],
            "train-step",
            isolated_directory + "/request.json",
            isolated_directory + "/outputs/report.json",
        ),
        Int32(0),
    )
    # When: A single real train process composes both native transitions privately.
    var code = _process(
        context[0],
        "train",
        directory + "/request.json",
        directory + "/outputs/report.json",
    )
    var report = _report(directory + "/outputs/report.json")
    if code != 0:
        raise Error("native_train_failed:" + _canonical(report.protocol_error))
    # Then: Four final artifacts exactly match two isolated updates; inline ordinals and generation links are contiguous.
    assert_equal(len(report.outputs), 4)
    assert_equal(_canonical(_field(report.provenance, "snapshots")), "[]")
    for declaration in request.expected_outputs():
        assert_equal(
            _read(directory + "/" + declaration.path()),
            _read(isolated_directory + "/" + declaration.path()),
        )
    var steps = _train_steps(report)
    assert_equal(len(steps), 2)
    assert_equal(_canonical(_field(steps[0], "step_ordinal")), '"00000000"')
    assert_equal(_canonical(_field(steps[1], "step_ordinal")), '"00000001"')
    assert_equal(
        _canonical(_field(steps[0], "outgoing_parameter_generation_id")),
        _canonical(_field(steps[1], "incoming_parameter_generation_id")),
    )
    var after = _field(_field(report.provenance, "update_evidence"), "after")
    assert_equal(_canonical(_field(after, "update_count")), '"2"')
    assert_equal(
        _canonical(_field(steps[1], "outgoing_parameter_generation_id")),
        _canonical(_field(after, "parameter_generation_id")),
    )
    _assert_actual_train_producer_chain(directory, request)


def _exercise_native_publish_no_partial_steps_or_state_when_second_train_loss_overflows() raises:
    # Given: One finite native step followed by a finite maximum target that overflows the second MSE loss.
    var context = _context()
    var directory = context[1] + "/train-late-overflow"
    var request = _train_fixture(directory, 2, True)
    # When: The single actual train request advances only private intermediate state before nonfinite failure.
    assert_equal(
        _process(
            context[0],
            "train",
            directory + "/request.json",
            directory + "/outputs/report.json",
        ),
        Int32(3),
    )
    # Then: Its failure report exposes no adopted steps, update evidence or next-state artifacts.
    var report = _report(directory + "/outputs/report.json")
    assert_equal(len(report.outputs), 0)
    assert_equal(_canonical(_field(report.provenance, "train_steps")), "[]")
    assert_equal(
        _canonical(_field(report.provenance, "update_evidence")), "null"
    )
    for declaration in request.expected_outputs():
        try:
            _ = read_file(
                directory + "/" + declaration.path(), 16 * 1024 * 1024
            )
        except _:
            continue
        raise Error("native_train_failure_published_partial_output")


def _exercise_native_refuse_gapped_train_grammar_before_opening_missing_artifacts() raises:
    # Given: Roles 00000000/00000002 and a missing input path whose I/O error must not win over grammar.
    var context = _context()
    var directory = context[1] + "/train-gap"
    _ = _train_fixture(directory, 2, False, True)
    # When / Then: Current contiguous-pair admission fails with usage before any artifact open or numerical execution.
    assert_equal(
        _process(
            context[0],
            "train",
            directory + "/request.json",
            directory + "/outputs/report.json",
        ),
        Int32(2),
    )
    assert_equal(len(_report(directory + "/outputs/report.json").outputs), 0)


def _exercise_native_round_trip_large_stored_fp32_loss_as_binary64_report_number() raises:
    # Given: Exact 1e9 FP32 targets; the stored MSE is 0x5D5E0B6B with the independent ECMAScript spelling below.
    var context = _context()
    var directory = context[1] + "/train-large-loss"
    _ = _train_fixture(directory, 1, False, False, True)
    # When: Real native loss stores, exact binary64 widening, Ryu emission and canonical report reparse run together.
    var code = _process(
        context[0],
        "train",
        directory + "/request.json",
        directory + "/outputs/report.json",
    )
    var report = _report(directory + "/outputs/report.json")
    if code != 0:
        raise Error(
            "native_large_train_loss_failed:"
            + _canonical(report.protocol_error)
        )
    # Then: An integral number spelling above 2**53 remains lawful floating-point evidence.
    var steps = _train_steps(report)
    assert_equal(_canonical(_field(steps[0], "loss")), "999999984306749400")


def _exercise_native_refuse_out_of_safe_range_integer_typed_configuration_before_train_execution() raises:
    # Given: The floating-evidence writer accepts binary64 numbers, but block_count is still an integer-typed field.
    var context = _context()
    var directory = context[1] + "/train-unsafe-integer"
    _ = _train_fixture(directory, 1, False, False, False, True)
    # When / Then: The same large loss spelling is refused here before artifacts/numerics; no next state is claimed.
    assert_equal(
        _process(
            context[0],
            "train",
            directory + "/request.json",
            directory + "/outputs/report.json",
        ),
        Int32(2),
    )
    assert_equal(len(_report(directory + "/outputs/report.json").outputs), 0)
