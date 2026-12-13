"""Native reset generation/event and complete independent API comparison cases."""

from std.collections import (
    List,
)
from std.testing import (
    assert_equal,
)
from kamerton_mojo.runner.dispatch.dispatch_types import (
    RunnerOutputPayload,
)
from kamerton_mojo.runner.dispatch.dispatch_types import (
    RunnerInputPayload,
)
from kamerton_mojo.runner.native.native_files import (
    read_file,
)
from kamerton_mojo.runner.types import (
    EngineRequest,
)
from tests.runner.runner_graph_snapshot_tests import (
    _canonical,
    _field,
)
from tests.byte_support import _bytes
from tests.runner.runner_snapshot_producer_identity_tests import (
    _value,
)
from kamerton_mojo.runner.reset.reset_preparation import (
    prepare_reset_artifacts,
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
from tests.native.native_reset_fixture_support import (
    _reset_fixture,
    _reset_text,
    _optimizer_payload_count,
)


def _expected_native_reset_outputs(
    directory: String,
    request: EngineRequest,
) raises -> List[RunnerOutputPayload]:
    var inputs = List[RunnerInputPayload]()
    for reference in request.inputs():
        inputs.append(
            RunnerInputPayload(
                reference, _read(directory + "/" + reference.path())
            )
        )
    var expected: List[RunnerOutputPayload]
    try:
        var prepared = prepare_reset_artifacts(request, inputs)
        expected = prepared.outputs()
    except error:
        raise Error("native_reset_api_failed:" + error.message())
    return expected^


def _assert_reset(trained: Bool) raises:
    var context = _context()
    var directory = context[1] + (
        "/reset-trained" if trained else "/reset-initial"
    )
    var request = _reset_fixture(directory, trained)
    var code = _process(
        context[0],
        "reset-neurons",
        directory + "/request.json",
        directory + "/outputs/report.json",
    )
    var report = _report(directory + "/outputs/report.json")
    if code != 0:
        raise Error("native_reset_failed:" + _canonical(report.protocol_error))
    assert_equal(len(report.outputs), 5)
    var before = _value(
        String(from_utf8=_read(directory + "/optimizer_state.json"))
    )
    var after = _value(
        String(
            from_utf8=_read(directory + "/outputs/next_optimizer_state.json")
        )
    )
    var before_count = _optimizer_payload_count(
        directory + "/optimizer_state_tensorpack.stpk"
    )
    var after_count = _optimizer_payload_count(
        directory + "/outputs/next_optimizer_state_tensorpack.stpk"
    )
    assert_equal(after_count, before_count)
    assert_equal(after_count, UInt64(1) if trained else UInt64(0))
    assert_equal(
        _canonical(
            _field(report.provenance, "source_state_configuration_sha256")
        ),
        _canonical(_field(before, "configuration_sha256")),
    )
    assert_equal(
        _canonical(_field(report.provenance, "update_evidence")), "null"
    )
    assert_equal(_canonical(_field(report.provenance, "snapshots")), "[]")
    assert_equal(_canonical(_field(report.provenance, "train_steps")), "[]")
    var event_bytes = _read(directory + "/outputs/neuron_reset_event.json")
    var event = _value(String(from_utf8=event_bytes))
    var generation = _reset_text(_field(event, "post_parameter_generation_id"))
    var omitted = String(from_utf8=event_bytes).replace(
        ',"post_parameter_generation_id":"' + generation + '"', ""
    )
    var generation_bytes = _bytes("kamerton-mojo-reset-generation-v1")
    generation_bytes.append(UInt8(0))
    for byte in omitted.as_bytes():
        generation_bytes.append(byte)
    assert_equal(generation, _hash(generation_bytes))
    assert_equal(
        generation, _reset_text(_field(after, "parameter_generation_id"))
    )
    assert_equal(
        _reset_text(_field(event, "action_identity_sha256")),
        report.request_sha256,
    )
    assert_equal(
        _reset_text(
            _field(event, "post_neuron_reset_generation_ledger_sha256")
        ),
        _hash(_read(directory + "/outputs/next_neuron_reset_ledger.json")),
    )
    assert_equal(
        _read(directory + "/parameters.stpk")
        != _read(directory + "/outputs/next_parameters.stpk"),
        True,
    )
    var expected = _expected_native_reset_outputs(directory, request)
    for index in range(len(expected)):
        var actual = _read(
            directory + "/" + expected[index].declaration().path()
        )
        assert_equal(actual, expected[index].bytes())
        assert_equal(report.outputs[index].sha256(), _hash(actual))


def _exercise_native_publish_initial_native_reset_with_exact_omitted_key_generation_and_five_artifacts() raises:
    # Case: Real current initial lineage feeds one strict reset, not an ordinary optimizer update.
    _assert_reset(False)


def _exercise_native_reset_compatible_trained_state_without_advancing_update_count() raises:
    # Case: The authenticated train-step report supplies later generation; batchless target preserves source cfg.
    _assert_reset(True)


def _exercise_native_refuse_invalid_or_noncanonical_reset_selection_without_partial_state() raises:
    var context = _context()
    for noncanonical in [False, True]:
        var directory = context[1] + (
            "/reset-noncanonical" if noncanonical else "/reset-invalid"
        )
        var request = _reset_fixture(
            directory, False, not noncanonical, noncanonical
        )
        assert_equal(
            _process(
                context[0],
                "reset-neurons",
                directory + "/request.json",
                directory + "/outputs/report.json",
            ),
            Int32(4) if noncanonical else Int32(2),
        )
        assert_equal(
            len(_report(directory + "/outputs/report.json").outputs), 0
        )
        for declaration in request.expected_outputs():
            try:
                _ = read_file(
                    directory + "/" + declaration.path(), 16 * 1024 * 1024
                )
            except _:
                continue
            raise Error("native_reset_failure_published_partial_output")
