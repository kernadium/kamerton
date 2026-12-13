"""Native graph/training initialization fixtures and exact API parity cases."""

from std.collections import (
    List,
)
from std.testing import (
    assert_equal,
)
from kamerton_mojo.configuration import (
    AuthenticatedInitializationInput,
    ConfigurationRecord,
)
from kamerton_mojo.runner.artifact.artifact_publication_types import (
    ArtifactWrite,
)
from kamerton_mojo.runner.dispatch.dispatch_types import (
    RunnerInputPayload,
    RunnerOutputPayload,
)
from kamerton_mojo.runner.configuration_admission import (
    _admit_configuration,
)
from kamerton_mojo.runner.initialization.initialization import (
    prepare_initialization,
    prepare_initialization_artifacts,
)
from kamerton_mojo.runner.types import (
    ArtifactReference,
    EngineRequest,
)
from tests.byte_support import _bytes
from tests.ordinary.ordinary_initialization_tests import (
    _init_request,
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


def _init_fixture(directory: String, training: Bool) raises -> EngineRequest:
    _directory(directory + "/outputs")
    var source = _init_request(training)
    for path in [
        "initial-parameters.stpk",
        "initialization.json",
        "initial-state.stpk",
        "initial-ledger.json",
        "initial-state.json",
    ]:
        source = source.replace(
            '"path":"' + path + '"', '"path":"outputs/' + path + '"'
        )
    var request = _parse(source)
    var writes = List[ArtifactWrite]()
    writes.append(
        ArtifactWrite(
            "seed.json",
            _bytes('{"parameter_seed":"0xffffffffffffffff"}'),
            False,
        )
    )
    writes.append(ArtifactWrite("request.json", _request_bytes(request), True))
    _write_fixture(directory, writes^)
    return request^


def _assert_init_case(suffix: String, training: Bool) raises:
    # Given: One graph-only or OPT-STATE-001 training request and seed snapshot in a fresh directory.
    var context = _context()
    var directory = context[1] + "/" + suffix
    var request = _init_fixture(directory, training)
    var request_path = directory + "/request.json"
    var report_path = directory + "/outputs/report.json"
    # When: The real literal executable invocation runs, with no shell or human stdout.
    assert_equal(
        _process(context[0], "init", request_path, report_path), Int32(0)
    )
    var report = _report(report_path)
    var expected: List[RunnerOutputPayload]
    try:
        var configuration = _admit_configuration(request)
        expected = prepare_initialization(
            configuration,
            AuthenticatedInitializationInput(UInt64.MAX),
            request.expected_outputs(),
        )
    except _:
        raise Error("native_test_expected_initialization_failed")
    # Then: Every process artifact equals the native API bytes, with exact current report identities.
    assert_equal(report.exit_code, Int32(0))
    assert_equal(report.request_sha256, _hash(request._source_snapshot()))
    assert_equal(len(report.outputs), 5 if training else 2)
    for index in range(len(expected)):
        var actual = _read(
            directory + "/" + expected[index].declaration().path()
        )
        assert_equal(actual, expected[index].bytes())
        assert_equal(report.outputs[index].sha256(), _hash(actual))
        assert_equal(report.outputs[index].byte_count(), String(len(actual)))


def _exercise_native_execute_exact_native_api_and_report_parity_when_graph_init_is_requested() raises:
    # Case: Shared case checks one literal graph-only init request.
    _assert_init_case("graph-init", False)


def _exercise_native_execute_all_five_exact_optimizer_state_artifacts_when_training_init_is_requested() raises:
    # Case: Shared case checks one literal OPT-STATE-001 training init request.
    _assert_init_case("training-init", True)


def _exercise_shared_initialization_matches_all_typed_artifacts() raises:
    var modes: List[Bool] = [False, True]
    for training in modes:
        var request = _parse(_init_request(training))
        var configuration: ConfigurationRecord
        try:
            configuration = _admit_configuration(request)
        except error:
            raise Error(
                "unexpected_initialization_configuration:" + error.identifier()
            )
        var seed = _bytes('{"parameter_seed":"0xffffffffffffffff"}')
        assert_equal(_hash(seed), request.inputs()[0].sha256())
        var inputs = List[RunnerInputPayload]()
        inputs.append(RunnerInputPayload(request.inputs()[0], seed^))
        var outputs: List[RunnerOutputPayload]
        var provenance: Bool
        try:
            var actual = prepare_initialization_artifacts(
                request, inputs, configuration
            )
            outputs = actual.outputs()
            provenance = Bool(actual.provenance())
        except error:
            raise Error("unexpected_shared_initialization:" + error.message())
        var expected: List[RunnerOutputPayload]
        try:
            expected = prepare_initialization(
                configuration,
                AuthenticatedInitializationInput(UInt64.MAX),
                request.expected_outputs(),
            )
        except error:
            raise Error("unexpected_typed_initialization:" + error.identifier())
        var case_id = "training" if training else "graph"
        assert_equal(len(outputs), 5 if training else 2, case_id)
        assert_equal(len(outputs), len(expected), case_id)
        assert_equal(provenance, False, case_id)
        for index in range(len(expected)):
            var member_id = case_id + ":" + expected[index].declaration().name()
            var declaration = outputs[index].declaration()
            var expected_declaration = expected[index].declaration()
            assert_equal(
                declaration.name(), expected_declaration.name(), member_id
            )
            assert_equal(
                declaration.path(), expected_declaration.path(), member_id
            )
            assert_equal(
                declaration.contract_id(),
                expected_declaration.contract_id(),
                member_id,
            )
            assert_equal(
                declaration.media_type(),
                expected_declaration.media_type(),
                member_id,
            )
            assert_equal(
                outputs[index].bytes(), expected[index].bytes(), member_id
            )


def _initialization_inputs_for_refusal(
    request: EngineRequest, case_id: String
) raises -> List[RunnerInputPayload]:
    var inputs = List[RunnerInputPayload]()
    if case_id == "missing_seed":
        return inputs^
    var seed = _bytes('{"parameter_seed":"0xffffffffffffffff"}')
    if case_id == "noncanonical_seed":
        seed = _bytes('{"parameter_seed": "0xffffffffffffffff"}')
    var count = String(len(seed))
    if case_id == "zero_byte_count":
        count = "0"
    if case_id == "wrong_byte_count":
        count = String(len(seed) - 1)
    var digest = _hash(seed)
    if case_id == "bad_digest" or case_id == "bad_seed_and_outputs":
        digest = "0" * 64
    var reference = request.inputs()[0]
    var payload = RunnerInputPayload(
        ArtifactReference(
            reference.name(),
            reference.contract_id(),
            reference.media_type(),
            reference.path(),
            count,
            digest,
        ),
        seed^,
    )
    inputs.append(payload.copy())
    if case_id == "duplicate_seed":
        inputs.append(payload.copy())
    return inputs^


def _exercise_shared_initialization_preserves_authentication_error_order() raises:
    var cases: List[String] = [
        "missing_seed",
        "duplicate_seed",
        "zero_byte_count",
        "wrong_byte_count",
        "bad_digest",
        "noncanonical_seed",
        "bad_seed_and_outputs",
        "bad_outputs_only",
    ]
    for case_id in cases:
        var source = _init_request(False)
        if case_id == "bad_seed_and_outputs" or case_id == "bad_outputs_only":
            source = source.replace(
                '"name":"initial_parameters"', '"name":"unexpected_parameters"'
            )
        var request = _parse(source)
        var configuration: ConfigurationRecord
        try:
            configuration = _admit_configuration(request)
        except error:
            raise Error(
                "unexpected_initialization_configuration:" + error.identifier()
            )
        var inputs = _initialization_inputs_for_refusal(request, case_id)
        var expected = String("invalid_initialization_input")
        if case_id == "missing_seed":
            expected = "missing_artifact_role:initialization_input"
        elif case_id == "duplicate_seed":
            expected = "duplicate_artifact_role:initialization_input"
        elif case_id == "zero_byte_count":
            expected = "invalid_initialization_input_byte_count"
        elif case_id == "bad_outputs_only":
            expected = "invalid_request"
        var refusal = String("not_refused")
        var exit_code = Int32(-1)
        var unimplemented = True
        try:
            _ = prepare_initialization_artifacts(request, inputs, configuration)
        except error:
            refusal = error.message()
            exit_code = error.exit_code()
            unimplemented = error.is_unimplemented()
        assert_equal(refusal, expected, case_id)
        assert_equal(exit_code, Int32(2), case_id)
        assert_equal(unimplemented, False, case_id)
