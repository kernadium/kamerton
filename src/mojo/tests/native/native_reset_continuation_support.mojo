"""Historical reset event retention through real native optimizer continuations."""

from std.collections import (
    List,
)
from std.testing import (
    assert_equal,
)
from kamerton_mojo.runner.artifact.artifact_publication_types import (
    ArtifactWrite,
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
from tests.runner.runner_snapshot_producer_identity_tests import (
    _value,
)
from tests.optimizer.state.optimizer_state_load_support import (
    _hash,
)
from tests.runner.runner_dispatch_test_support import (
    _parse,
)
from tests.native.native_process_support import (
    _context,
    _directory,
    _read,
    _report,
    _process,
    _request_bytes,
    _write_fixture,
)
from tests.native.native_training_process_support import (
    _training_fixture,
)
from tests.native.native_reset_fixture_support import (
    _reset_fixture,
)


def _training_after_reset_fixture(
    directory: String,
    producer_directory: String,
    reset_directory: String,
    omit_event: Bool = False,
) raises -> EngineRequest:
    # Independent invocation owns relocated snapshots; no ambient discovery or initial-state fallback.
    var template_directory = directory + "/template"
    var request = _training_fixture(template_directory, False)
    var producer = _report(producer_directory + "/outputs/report.json")
    request._request_id = "native-training-after-reset"
    var original_inputs = request.inputs()
    request._inputs = List[ArtifactReference]()
    var writes = List[ArtifactWrite]()
    _directory(directory + "/outputs")
    for original in original_inputs:
        var source_path = template_directory + "/" + original.path()
        var reference = original
        for produced in producer.outputs:
            if produced.name() == "next_" + original.name():
                reference = ArtifactReference(
                    original.name(),
                    produced.contract_id(),
                    produced.media_type(),
                    original.path(),
                    produced.byte_count(),
                    produced.sha256(),
                )
                source_path = producer_directory + "/" + produced.path()
        var bytes = _read(source_path)
        request._inputs.append(reference)
        writes.append(ArtifactWrite(reference.path(), bytes^, False))
    var report_bytes = _read(producer_directory + "/outputs/report.json")
    request._inputs.append(
        ArtifactReference(
            "parameter_state_report",
            "kamerton:engine_protocol:1.0",
            "application/json",
            "parameter_state_report.json",
            String(len(report_bytes)),
            _hash(report_bytes),
        )
    )
    writes.append(
        ArtifactWrite("parameter_state_report.json", report_bytes^, False)
    )
    if not omit_event:
        var event = _read(reset_directory + "/outputs/neuron_reset_event.json")
        request._inputs.append(
            ArtifactReference(
                "last_reset_event",
                "kamerton:engine_protocol:1.0",
                "application/json",
                "last_reset_event.json",
                String(len(event)),
                _hash(event),
            )
        )
        writes.append(ArtifactWrite("last_reset_event.json", event^, False))
    request = _parse(String(from_utf8=_request_bytes(request)))
    writes.append(ArtifactWrite("request.json", _request_bytes(request), True))
    _write_fixture(directory, writes^)
    return request^


def _exercise_native_resume_direct_reset_then_preserve_its_historical_event_after_real_optimizer_updates() raises:
    var context = _context()
    var root = context[1] + "/reset-continuation"
    var reset_directory = root + "/reset"
    _ = _reset_fixture(reset_directory, False)
    assert_equal(
        _process(
            context[0],
            "reset-neurons",
            reset_directory + "/request.json",
            reset_directory + "/outputs/report.json",
        ),
        Int32(0),
    )
    var event = _read(reset_directory + "/outputs/neuron_reset_event.json")
    var ledger = _read(
        reset_directory + "/outputs/next_neuron_reset_ledger.json"
    )
    var reset_parameters = _read(
        reset_directory + "/outputs/next_parameters.stpk"
    )
    var producer_directory = reset_directory
    for ordinal in range(2):
        var directory = root + "/step-" + String(ordinal)
        _ = _training_after_reset_fixture(
            directory, producer_directory, reset_directory
        )
        var code = _process(
            context[0],
            "train-step",
            directory + "/request.json",
            directory + "/outputs/report.json",
        )
        var report = _report(directory + "/outputs/report.json")
        if code != 0:
            raise Error(
                "native_training_after_reset_failed:"
                + _canonical(report.protocol_error)
            )
        var after = _field(
            _field(report.provenance, "update_evidence"), "after"
        )
        assert_equal(
            _canonical(_field(after, "update_count")),
            '"' + String(ordinal + 1) + '"',
        )
        assert_equal(_read(directory + "/last_reset_event.json"), event)
        assert_equal(
            _read(directory + "/outputs/next_neuron_reset_ledger.json"), ledger
        )
        assert_equal(
            _read(directory + "/outputs/next_parameters.stpk")
            != reset_parameters,
            True,
        )
        assert_equal(
            _canonical(_field(after, "parameter_generation_id"))
            != _canonical(
                _field(
                    _value(String(from_utf8=event)),
                    "post_parameter_generation_id",
                )
            ),
            True,
        )
        producer_directory = directory


def _exercise_native_refuse_reset_state_without_its_exact_retained_event_before_training() raises:
    var context = _context()
    var root = context[1] + "/reset-missing-event"
    var reset_directory = root + "/reset"
    _ = _reset_fixture(reset_directory, False)
    assert_equal(
        _process(
            context[0],
            "reset-neurons",
            reset_directory + "/request.json",
            reset_directory + "/outputs/report.json",
        ),
        Int32(0),
    )
    var directory = root + "/step"
    var request = _training_after_reset_fixture(
        directory, reset_directory, reset_directory, True
    )
    assert_equal(
        _process(
            context[0],
            "train-step",
            directory + "/request.json",
            directory + "/outputs/report.json",
        ),
        Int32(2),
    )
    assert_equal(len(_report(directory + "/outputs/report.json").outputs), 0)
    for declaration in request.expected_outputs():
        try:
            _ = read_file(
                directory + "/" + declaration.path(), 16 * 1024 * 1024
            )
        except _:
            continue
        raise Error(
            "native_missing_reset_event_failure_published_partial_output"
        )
