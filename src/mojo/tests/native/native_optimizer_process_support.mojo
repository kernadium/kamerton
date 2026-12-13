"""Monolithic/isolated native optimizer fixtures and authenticated gradient cases."""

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
    OutputDeclaration,
)
from tests.runner.runner_graph_snapshot_tests import (
    _canonical,
    _field,
)
from tests.byte_support import _bytes
from kamerton_mojo.tensorpack import (
    ResourceBudget,
    TensorRecord,
    read_tensor_pack,
    write_tensor_pack,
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


def _execute_isolated_backward_fixture(
    graph_directory: String,
    monolithic: String,
    step: EngineRequest,
    binary: String,
) raises:
    _directory(graph_directory + "/outputs")
    var graph = _parse(String(from_utf8=_request_bytes(step)))
    graph._verb = "backward"
    graph._request_id = "isolated-backward-phase"
    graph._inputs = List[ArtifactReference]()
    var graph_writes = List[ArtifactWrite]()
    for reference in step.inputs():
        if (
            reference.name() != "parameters"
            and reference.name() != "input"
            and reference.name() != "target"
        ):
            continue
        graph._inputs.append(reference)
        graph_writes.append(
            ArtifactWrite(
                reference.path(),
                _read(monolithic + "/" + reference.path()),
                False,
            )
        )
    graph._expected_outputs = List[OutputDeclaration]()
    for role in ["backward_output", "gradient_snapshot"]:
        graph._expected_outputs.append(
            OutputDeclaration(
                role,
                "kamerton:tensorpack:1.0",
                "application/vnd.kamerton.tensorpack.v1",
                "outputs/" + role + ".stpk",
            )
        )
    graph = _parse(String(from_utf8=_request_bytes(graph)))
    graph_writes.append(
        ArtifactWrite("request.json", _request_bytes(graph), True)
    )
    _write_fixture(graph_directory, graph_writes^)
    assert_equal(
        _process(
            binary,
            "backward",
            graph_directory + "/request.json",
            graph_directory + "/outputs/report.json",
        ),
        Int32(0),
    )


def _inject_authenticated_nonfinite_gradient(
    mut gradient_bytes: List[UInt8],
    mut report_bytes: List[UInt8],
) raises:
    var old_sha = _hash(gradient_bytes)
    try:
        var records = read_tensor_pack(
            gradient_bytes,
            old_sha,
            ResourceBudget(
                UInt64(len(gradient_bytes)),
                UInt32.MAX,
                UInt64(len(gradient_bytes)),
            ),
        ).records()
        var payload = records[0].payload()
        payload[0] = UInt8(0)
        payload[1] = UInt8(0)
        payload[2] = UInt8(0xC0)
        payload[3] = UInt8(0x7F)
        records[0] = TensorRecord(
            records[0].name(),
            records[0].element_data_type(),
            records[0].shape(),
            payload,
        )
        gradient_bytes = write_tensor_pack(
            records, ResourceBudget(UInt64.MAX, UInt32.MAX, UInt64.MAX)
        )
    except _:
        raise Error("native_nonfinite_gradient_fixture_encoding_failed")
    report_bytes = _bytes(
        String(from_utf8=report_bytes).replace(old_sha, _hash(gradient_bytes))
    )


def _retain_next_optimizer_outputs(
    mut request: EngineRequest,
    step: EngineRequest,
):
    request._expected_outputs = List[OutputDeclaration]()
    for declaration in step.expected_outputs():
        if (
            declaration.name() == "next_parameters"
            or declaration.name() == "next_optimizer_state"
            or declaration.name() == "next_optimizer_state_tensorpack"
            or declaration.name() == "next_neuron_reset_ledger"
        ):
            request._expected_outputs.append(declaration)


def _optimizer_fixture(
    directory: String, frozen: Bool, nonfinite: Bool = False
) raises -> EngineRequest:
    var context = _context()
    var monolithic = directory + "/monolithic"
    var step = _training_fixture(monolithic, frozen)
    assert_equal(
        _process(
            context[0],
            "train-step",
            monolithic + "/request.json",
            monolithic + "/outputs/report.json",
        ),
        Int32(0),
    )
    var graph_directory = directory + "/backward"
    _execute_isolated_backward_fixture(
        graph_directory, monolithic, step, context[0]
    )
    var gradient_bytes = _read(
        graph_directory + "/outputs/gradient_snapshot.stpk"
    )
    var report_bytes = _read(graph_directory + "/outputs/report.json")
    if nonfinite:
        _inject_authenticated_nonfinite_gradient(gradient_bytes, report_bytes)
    _directory(directory + "/outputs")
    var request = _parse(String(from_utf8=_request_bytes(step)))
    request._verb = "apply-optimizer"
    request._request_id = "isolated-optimizer-phase"
    request._inputs = List[ArtifactReference]()
    var writes = List[ArtifactWrite]()
    for reference in step.inputs():
        if reference.name() == "input" or reference.name() == "target":
            continue
        request._inputs.append(reference)
        writes.append(
            ArtifactWrite(
                reference.path(),
                _read(monolithic + "/" + reference.path()),
                False,
            )
        )
    request._inputs.append(
        ArtifactReference(
            "gradient_snapshot",
            "kamerton:tensorpack:1.0",
            "application/vnd.kamerton.tensorpack.v1",
            "gradient.stpk",
            String(len(gradient_bytes)),
            _hash(gradient_bytes),
        )
    )
    request._inputs.append(
        ArtifactReference(
            "gradient_snapshot_report",
            "kamerton:engine_protocol:1.0",
            "application/json",
            "gradient-producer.json",
            String(len(report_bytes)),
            _hash(report_bytes),
        )
    )
    writes.append(ArtifactWrite("gradient.stpk", gradient_bytes^, False))
    writes.append(ArtifactWrite("gradient-producer.json", report_bytes^, False))
    _retain_next_optimizer_outputs(request, step)
    request = _parse(String(from_utf8=_request_bytes(request)))
    writes.append(ArtifactWrite("request.json", _request_bytes(request), True))
    _write_fixture(directory, writes^)
    return request^


def _assert_optimizer_phase(frozen: Bool) raises:
    # Given: Identical actual initial state/input/target/freeze contents in composed and isolated graph phases.
    var context = _context()
    var directory = context[1] + (
        "/optimizer-frozen" if frozen else "/optimizer-update"
    )
    var request = _optimizer_fixture(directory, frozen)
    # When: The literal optimizer process imports its authentic gradient snapshot and does no graph work.
    var code = _process(
        context[0],
        "apply-optimizer",
        directory + "/request.json",
        directory + "/outputs/report.json",
    )
    var report = _report(directory + "/outputs/report.json")
    if code != 0:
        raise Error(
            "native_optimizer_phase_failed:" + _canonical(report.protocol_error)
        )
    # Then: Every next-state byte and phase-derived generation equals the composed native train-step.
    assert_equal(len(report.outputs), 4)
    assert_equal(_canonical(_field(report.provenance, "snapshots")), "[]")
    for declaration in request.expected_outputs():
        assert_equal(
            _read(directory + "/" + declaration.path()),
            _read(directory + "/monolithic/" + declaration.path()),
        )
    var monolithic = _report(directory + "/monolithic/outputs/report.json")
    assert_equal(
        _canonical(_field(report.provenance, "update_evidence")),
        _canonical(_field(monolithic.provenance, "update_evidence")),
    )
    assert_equal(
        _canonical(
            _field(report.provenance, "source_state_configuration_sha256")
        ),
        _canonical(
            _field(monolithic.provenance, "source_state_configuration_sha256")
        ),
    )


def _exercise_native_match_composed_training_when_native_gradients_are_applied_in_an_isolated_process() raises:
    # Case: Real nonfrozen optimizer phases are compared through all four state artifacts.
    _assert_optimizer_phase(False)


def _exercise_native_match_composed_all_frozen_generation_when_gradients_are_applied_separately() raises:
    # Case: Equal parameter fingerprints do not replace the phase-stable freshness generation.
    _assert_optimizer_phase(True)


def _exercise_native_refuse_authenticated_nonfinite_imported_gradients_without_partial_optimizer_outputs() raises:
    # Given: Current canonical producer bindings and a complete CRC-valid gradient pack containing a NaN word.
    var context = _context()
    var directory = context[1] + "/optimizer-nonfinite"
    var request = _optimizer_fixture(directory, False, True)
    # When: The graph-free native consumer authenticates its physical inventory and exact FP32 words.
    var code = _process(
        context[0],
        "apply-optimizer",
        directory + "/request.json",
        directory + "/outputs/report.json",
    )
    var report = _report(directory + "/outputs/report.json")
    if code != 3:
        raise Error(
            "native_optimizer_expected_nonfinite:"
            + _canonical(report.protocol_error)
        )
    # Then: No successful state/evidence or partial output is published.
    assert_equal(len(report.outputs), 0)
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
        raise Error("native_optimizer_failure_published_partial_output")
