"""Exact initial/trained reset source, lineage, selection and output fixture capture."""

from std.collections import (
    List,
)
from std.testing import (
    assert_equal,
)
from kamerton_mojo.runner.artifact.artifact_publication_types import (
    ArtifactWrite,
)
from kamerton_mojo.runner.report.report_parsing import (
    _ParsedReport,
)
from kamerton_mojo.runner.types import (
    ArtifactReference,
    EngineRequest,
    RunnerJsonValue,
)
from tests.byte_support import _bytes
from tests.native.native_training_process_support import (
    _set_output_declarations,
)
from tests.ordinary.ordinary_initialization_tests import (
    _configuration as _initial_configuration,
)
from tests.runner.runner_snapshot_producer_identity_tests import (
    _value,
)
from kamerton_mojo.configuration.serialization import (
    serialize_configuration,
)
from kamerton_mojo.runner.snapshot.snapshot_json import (
    text,
)
from kamerton_mojo.tensorpack import (
    ResourceBudget,
    TensorRecord,
    read_tensor_pack,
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
from tests.native.native_initialization_support import (
    _init_fixture,
)
from tests.native.native_training_process_support import (
    _training_fixture,
)


def _append_reset_source_artifacts(
    mut request: EngineRequest,
    mut writes: List[ArtifactWrite],
    source_report: _ParsedReport,
    producer_directory: String,
) raises:
    for reference in source_report.outputs:
        var role = reference.name()
        if role == "initial_parameters" or role == "next_parameters":
            role = "parameters"
        elif (
            role == "initial_optimizer_state" or role == "next_optimizer_state"
        ):
            role = "optimizer_state"
        elif (
            role == "initial_optimizer_state_tensorpack"
            or role == "next_optimizer_state_tensorpack"
        ):
            role = "optimizer_state_tensorpack"
        elif (
            role == "initial_neuron_reset_ledger"
            or role == "next_neuron_reset_ledger"
        ):
            role = "neuron_reset_ledger"
        if (
            role != "parameters"
            and role != "optimizer_state"
            and role != "optimizer_state_tensorpack"
            and role != "neuron_reset_ledger"
            and role != "initialization_record"
        ):
            continue
        var bytes = _read(producer_directory + "/" + reference.path())
        var path = role + (
            ".json" if reference.media_type() == "application/json" else ".stpk"
        )
        request._inputs.append(
            ArtifactReference(
                role,
                reference.contract_id(),
                reference.media_type(),
                path,
                String(len(bytes)),
                _hash(bytes),
            )
        )
        writes.append(ArtifactWrite(path, bytes^, False))


def _append_trained_reset_lineage(
    mut request: EngineRequest,
    mut writes: List[ArtifactWrite],
    producer_directory: String,
) raises:
    for role in ["initialization_record", "parameter_state_report"]:
        var bytes = _read(
            producer_directory
            + (
                "/initialization_record.json" if role
                == "initialization_record" else "/outputs/report.json"
            )
        )
        var path = role + ".json"
        request._inputs.append(
            ArtifactReference(
                role,
                "kamerton:initialization:1.0" if role
                == "initialization_record" else "kamerton:engine_protocol:1.0",
                "application/json",
                path,
                String(len(bytes)),
                _hash(bytes),
            )
        )
        writes.append(ArtifactWrite(path, bytes^, False))


def _set_reset_outputs(mut request: EngineRequest):
    _set_output_declarations(
        request,
        [
            "next_parameters",
            "next_optimizer_state",
            "next_optimizer_state_tensorpack",
            "next_neuron_reset_ledger",
            "neuron_reset_event",
        ],
    )


def _reset_fixture(
    directory: String,
    trained: Bool,
    invalid: Bool = False,
    noncanonical: Bool = False,
) raises -> EngineRequest:
    var context = _context()
    var producer_directory = directory + "/source"
    var request: EngineRequest
    if trained:
        request = _training_fixture(producer_directory, False)
        assert_equal(
            _process(
                context[0],
                "train-step",
                producer_directory + "/request.json",
                producer_directory + "/outputs/report.json",
            ),
            Int32(0),
        )
    else:
        request = _init_fixture(producer_directory, True)
        assert_equal(
            _process(
                context[0],
                "init",
                producer_directory + "/request.json",
                producer_directory + "/outputs/report.json",
            ),
            Int32(0),
        )
    var source_report = _report(producer_directory + "/outputs/report.json")
    _directory(directory + "/outputs")
    var configuration = _initial_configuration(True)
    var configuration_bytes: List[UInt8]
    try:
        configuration_bytes = serialize_configuration(configuration)
    except _:
        raise Error("native_reset_fixture_configuration_failed")
    request._configuration = _value(String(from_utf8=configuration_bytes))
    request._verb = "reset-neurons"
    request._request_id = "native-reset"
    request._inputs = List[ArtifactReference]()
    var writes = List[ArtifactWrite]()
    _append_reset_source_artifacts(
        request, writes, source_report, producer_directory
    )
    if trained:
        _append_trained_reset_lineage(request, writes, producer_directory)
    var selection = _bytes(
        (
            '{"selected_coordinates": [' if noncanonical else '{"selected_coordinates":['
        )
        + '{"block_number":"0","intermediate_index":"'
        + ("3" if invalid else "1")
        + '"}]}'
    )
    request._inputs.append(
        ArtifactReference(
            "reset_selection",
            "kamerton:engine_protocol:1.0",
            "application/json",
            "reset_selection.json",
            String(len(selection)),
            _hash(selection),
        )
    )
    writes.append(ArtifactWrite("reset_selection.json", selection^, False))
    _set_reset_outputs(request)
    request = _parse(String(from_utf8=_request_bytes(request)))
    writes.append(ArtifactWrite("request.json", _request_bytes(request), True))
    _write_fixture(directory, writes^)
    return request^


def _reset_text(value: RunnerJsonValue) raises -> String:
    try:
        return text(value)
    except _:
        raise Error("native_reset_evidence_string_expected")


def _optimizer_payload_count(path: String) raises -> UInt64:
    # The OPT-STATE-001 count lives in its authenticated uint64 TensorPack record, not the JSON descriptor.
    var bytes = _read(path)
    var sha = _hash(bytes)
    var records: List[TensorRecord]
    try:
        records = read_tensor_pack(
            bytes,
            sha,
            ResourceBudget(UInt64(len(bytes)), UInt32.MAX, UInt64(len(bytes))),
        ).records()
    except _:
        raise Error("native_reset_optimizer_payload_decode_failed")
    for index in range(len(records)):
        if records[index].name() == "optimizer_state.update_count":
            var payload = records[index].payload()
            assert_equal(len(payload), 8)
            var count = UInt64(0)
            for offset in range(8):
                count |= UInt64(payload[offset]) << UInt64(8 * offset)
            return count
    raise Error("native_reset_optimizer_update_count_missing")
