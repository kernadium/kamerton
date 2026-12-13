"""Exact producer-bound later state resume and stale/missing authority cases."""

from std.collections import (
    List,
)
from std.testing import (
    assert_equal,
)
from kamerton_mojo.runner.artifact.artifact_publication_types import (
    ArtifactWrite,
)
from kamerton_mojo.runner.request.request_parsing import (
    _TokenCursor,
)
from kamerton_mojo.runner.types import (
    ArtifactReference,
    EngineRequest,
    OutputDeclaration,
    RunnerJsonTokenKind,
    RunnerJsonValue,
)
from tests.runner.runner_graph_snapshot_tests import (
    _canonical,
    _field,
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


def _resume_training_fixture(
    directory: String,
    omit_authority: Bool = False,
    graph: Bool = False,
    stale_descriptor: Bool = False,
) raises -> EngineRequest:
    var context = _context()
    var first_directory = directory + "/first"
    var first = _training_fixture(first_directory, True)
    assert_equal(
        _process(
            context[0],
            "train-step",
            first_directory + "/request.json",
            first_directory + "/outputs/report.json",
        ),
        Int32(0),
    )
    var produced = _report(first_directory + "/outputs/report.json")
    var request = _parse(String(from_utf8=_request_bytes(first)))
    request._request_id = "native-resumed-transaction"
    request._inputs = List[ArtifactReference]()
    var writes = List[ArtifactWrite]()
    _directory(directory + "/outputs")
    for reference in first.inputs():
        var role = reference.name()
        if (
            graph
            and role != "parameters"
            and role != "input"
            and role != "target"
        ):
            continue
        var source_reference = reference
        for next in produced.outputs:
            if next.name() == "next_" + role and not (
                stale_descriptor and role == "optimizer_state"
            ):
                source_reference = next
        var bytes = _read(first_directory + "/" + source_reference.path())
        request._inputs.append(
            ArtifactReference(
                role,
                reference.contract_id(),
                reference.media_type(),
                reference.path(),
                String(len(bytes)),
                _hash(bytes),
            )
        )
        writes.append(ArtifactWrite(reference.path(), bytes^, False))
    if not omit_authority:
        var bytes = _read(first_directory + "/outputs/report.json")
        request._inputs.append(
            ArtifactReference(
                "parameter_state_report",
                "kamerton:engine_protocol:1.0",
                "application/json",
                "parameter-producer.json",
                String(len(bytes)),
                _hash(bytes),
            )
        )
        writes.append(ArtifactWrite("parameter-producer.json", bytes^, False))
    if graph:
        request._verb = "backward"
        request._expected_outputs = List[OutputDeclaration]()
        for role in ["backward_output", "gradient_snapshot"]:
            request._expected_outputs.append(
                OutputDeclaration(
                    role,
                    "kamerton:tensorpack:1.0",
                    "application/vnd.kamerton.tensorpack.v1",
                    "outputs/" + role + ".stpk",
                )
            )
    request = _parse(String(from_utf8=_request_bytes(request)))
    writes.append(ArtifactWrite("request.json", _request_bytes(request), True))
    _write_fixture(directory, writes^)
    return request^


def _exercise_native_resume_all_frozen_state_using_complete_actual_producer_without_replacing_generation() raises:
    # Given: A real prior all-frozen update whose unchanged parameters remain historical initial bytes.
    var context = _context()
    var directory = context[1] + "/resume-produced"
    _ = _resume_training_fixture(directory)
    var previous = _report(directory + "/parameter-producer.json")
    # When: A fresh process authenticates all four produced state members and applies its second transaction.
    var code = _process(
        context[0],
        "train-step",
        directory + "/request.json",
        directory + "/outputs/report.json",
    )
    var report = _report(directory + "/outputs/report.json")
    if code != 0:
        raise Error(
            "native_produced_state_resume_failed:"
            + _canonical(report.protocol_error)
        )
    # Then: The actual previous generation is incoming; generation/count advance without changing parameter bytes.
    var update = _field(report.provenance, "update_evidence")
    var before = _field(update, "before")
    var after = _field(update, "after")
    var previous_after = _field(
        _field(previous.provenance, "update_evidence"), "after"
    )
    assert_equal(
        _canonical(_field(before, "parameter_generation_id")),
        _canonical(_field(previous_after, "parameter_generation_id")),
    )
    assert_equal(_canonical(_field(before, "update_count")), '"1"')
    assert_equal(_canonical(_field(after, "update_count")), '"2"')
    assert_equal(
        _canonical(_field(before, "parameter_generation_id"))
        != _canonical(_field(after, "parameter_generation_id")),
        True,
    )
    assert_equal(
        _read(directory + "/parameters.stpk"),
        _read(directory + "/outputs/next_parameters.stpk"),
    )


def _exercise_native_refuse_later_all_frozen_state_without_its_parameter_producer() raises:
    # Given: A real all-frozen update, exact historical initial parameter bytes, and no producer report.
    var context = _context()
    var directory = context[1] + "/resume-no-authority"
    _ = _resume_training_fixture(directory, True)
    # When: A new process receives this later state as if it were report-free initial state.
    assert_equal(
        _process(
            context[0],
            "train-step",
            directory + "/request.json",
            directory + "/outputs/report.json",
        ),
        Int32(2),
    )
    # Then: It does not fall back to equal byte fingerprints or publish a next-state claim.
    assert_equal(len(_report(directory + "/outputs/report.json").outputs), 0)


def _exercise_native_preserve_adopted_later_generation_and_independent_fingerprint_in_graph_gradients() raises:
    # Given: Unchanged initial parameter bytes with an actual later all-frozen producer generation.
    var context = _context()
    var directory = context[1] + "/resume-graph"
    _ = _resume_training_fixture(directory, False, True)
    # When: A fresh backward process adopts that producer and executes one actual forward/reverse.
    var code = _process(
        context[0],
        "backward",
        directory + "/request.json",
        directory + "/outputs/report.json",
    )
    var report = _report(directory + "/outputs/report.json")
    if code != 0:
        raise Error(
            "native_produced_graph_failed:" + _canonical(report.protocol_error)
        )
    # Then: Its gradient snapshot keeps authoritative freshness distinct from the independent byte fingerprint.
    var snapshot: RunnerJsonValue
    var snapshots = _field(report.provenance, "snapshots")
    try:
        var cursor = _TokenCursor(snapshots.tokens())
        cursor.take_kind(RunnerJsonTokenKind.array_start)
        snapshot = cursor.take_json_value()
    except _:
        raise Error("native_produced_graph_snapshot_missing")
    var previous = _report(directory + "/parameter-producer.json")
    var previous_after = _field(
        _field(previous.provenance, "update_evidence"), "after"
    )
    assert_equal(
        _canonical(_field(snapshot, "parameter_generation_id")),
        _canonical(_field(previous_after, "parameter_generation_id")),
    )
    assert_equal(
        _canonical(_field(snapshot, "parameter_generation_id"))
        != _canonical(_field(snapshot, "parameter_fingerprint_sha256")),
        True,
    )


def _exercise_native_refuse_unrelated_valid_descriptor_before_resuming_produced_state() raises:
    # Given: A real later producer plus its valid initial descriptor substituted for the produced descriptor.
    var context = _context()
    var directory = context[1] + "/resume-stale-descriptor"
    _ = _resume_training_fixture(directory, False, False, True)
    # When: The fresh process authenticates all input bytes and joins their four exact produced identities.
    assert_equal(
        _process(
            context[0],
            "train-step",
            directory + "/request.json",
            directory + "/outputs/report.json",
        ),
        Int32(2),
    )
    # Then: Valid codec bytes are not accepted as unrelated authority; no next-state output is claimed.
    assert_equal(len(_report(directory + "/outputs/report.json").outputs), 0)
