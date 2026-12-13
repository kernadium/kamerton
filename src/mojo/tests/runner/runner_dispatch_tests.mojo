"""BDD coverage for one authenticated ordinary runner dispatch."""

from std.collections import List
from std.testing import assert_equal, TestSuite

from kamerton_mojo.cryptography.sha256 import _sha256_hex
from kamerton_mojo.runner.dispatch.dispatch_types import (
    DispatchRoute,
    RunnerInputPayload,
)
from kamerton_mojo.runner.train.training_phase_identity import (
    derive_update_generation,
)
from kamerton_mojo.runner.types import ArtifactReference
from tests.runner.runner_dispatch_test_support import (
    _BAD_OUTPUT_SET,
    _BAD_REACHED_ROUTE,
    _BAD_REPORT_DIGEST,
    _CAPABILITY_REFUSAL,
    _NONCANONICAL_REPORT,
    _NOT_IMPLEMENTED,
    _TestExecutor,
    _dispatch_refusal,
    _dispatch_request,
    _dispatch_success,
    _forward_request,
    _parse,
    _request_with_input,
    _route,
)
from tests.byte_support import _bytes
from tests.runner.runner_artifact_writer_support import (
    _FAIL_BEFORE_COMMIT,
    _TestWriter,
)


def test_should_select_every_closed_route_when_verb_is_registered() raises:
    # Given: The exact twelve ordinary PROTOCOL-001 verbs.
    var verbs = List[String]()
    verbs.append("capabilities")
    verbs.append("init")
    verbs.append("forward")
    verbs.append("backward")
    verbs.append("backward-from-cache")
    verbs.append("apply-optimizer")
    verbs.append("train-step")
    verbs.append("train")
    verbs.append("inspect")
    verbs.append("reset-neurons")
    verbs.append("dump-activations")
    verbs.append("selftest")
    var routes = List[DispatchRoute]()
    routes.append(DispatchRoute.capabilities)
    routes.append(DispatchRoute.initialize)
    routes.append(DispatchRoute.forward)
    routes.append(DispatchRoute.backward)
    routes.append(DispatchRoute.backward_from_cache)
    routes.append(DispatchRoute.apply_optimizer)
    routes.append(DispatchRoute.train_step)
    routes.append(DispatchRoute.train)
    routes.append(DispatchRoute.inspect)
    routes.append(DispatchRoute.reset_neurons)
    routes.append(DispatchRoute.dump_activations)
    routes.append(DispatchRoute.selftest)
    # When: Each verb crosses the closed route selector.
    # Then: Its exact consumer route and reverse verb mapping agree.
    assert_equal(len(verbs), 12)
    for index in range(len(verbs)):
        var route = _route(verbs[index])
        assert_equal(route == routes[index], True)
        assert_equal(route.verb(), verbs[index])


def test_should_refuse_unknown_verb_when_route_is_selected() raises:
    # Given: An unregistered verb name.
    var refused = False
    # When: It crosses the same ordinary closed selector.
    try:
        _ = _route("unknown_verb_a")
    except _:
        refused = True
    # Then: No engine route can be reached.
    assert_equal(refused, True)


def _generation(
    source: String,
    count: UInt64,
    input: ArtifactReference,
    target: ArtifactReference,
    freeze: ArtifactReference,
    configuration: String = "a" * 64,
    initialization: String = "c" * 64,
) raises -> String:
    try:
        return derive_update_generation(
            configuration,
            source,
            count,
            input,
            target,
            freeze,
            initialization,
        )
    except error:
        raise Error("unexpected_private_generation_refusal:" + error.message())


def _phase_reference(
    name: String, digest: String, path: String = "input.stpk"
) -> ArtifactReference:
    return ArtifactReference(
        name,
        "kamerton:tensorpack:1.0",
        "application/vnd.kamerton.tensorpack.v1",
        path,
        "8",
        digest,
    )


def test_should_derive_same_update_generation_when_phase_roles_and_paths_are_relocated() raises:
    # Given: One authenticated predecessor and exact original contents in isolated roles.
    var input = _phase_reference("input", "d" * 64)
    var target = _phase_reference("target", "e" * 64)
    var freeze = ArtifactReference(
        "freeze_selection",
        "kamerton:engine_protocol:1.0",
        "application/json",
        "freeze.json",
        "24",
        "f" * 64,
    )
    var isolated = _generation("0" * 64, UInt64(2), input, target, freeze)
    # When: The same ordinary transaction appears in a monolithic train ordinal.
    var train_input = _phase_reference(
        "step_00000003_input", "d" * 64, "relocated/input.stpk"
    )
    var train_target = _phase_reference(
        "step_00000003_target", "e" * 64, "relocated/target.stpk"
    )
    var train_freeze = ArtifactReference(
        "freeze_selection",
        freeze.contract_id(),
        freeze.media_type(),
        "relocated/freeze.json",
        freeze.byte_count(),
        freeze.sha256(),
    )
    # Then: Neither role spelling nor path changes the engine-private generation.
    assert_equal(
        isolated,
        _generation(
            "0" * 64, UInt64(2), train_input, train_target, train_freeze
        ),
    )
    assert_equal(
        isolated, _generation("0" * 64, UInt64(2), input, target, freeze)
    )


def test_should_bind_transaction_identities_and_advance_even_when_all_frozen() raises:
    # Given: Exact phase inputs and an authenticated source generation/count.
    var input = _phase_reference("input", "d" * 64)
    var target = _phase_reference("target", "e" * 64)
    var freeze = ArtifactReference(
        "freeze_selection",
        "kamerton:engine_protocol:1.0",
        "application/json",
        "freeze.json",
        "24",
        "f" * 64,
    )
    var first = _generation("0" * 64, UInt64(0), input, target, freeze)
    # When: A later update retains parameter bits but advances the authenticated chain.
    var second = _generation(first, UInt64(1), input, target, freeze)
    # Then: All relevant phase authorities and the existing update receipt affect identity.
    assert_equal(first != "0" * 64, True)
    assert_equal(first != second, True)
    assert_equal(
        first != _generation("0" * 64, UInt64(1), input, target, freeze), True
    )
    assert_equal(
        first
        != _generation(
            "0" * 64, UInt64(0), input, target, freeze, configuration="1" * 64
        ),
        True,
    )
    assert_equal(
        first
        != _generation(
            "0" * 64, UInt64(0), input, target, freeze, initialization="1" * 64
        ),
        True,
    )
    assert_equal(
        first
        != _generation(
            "0" * 64,
            UInt64(0),
            _phase_reference("input", "1" * 64),
            target,
            freeze,
        ),
        True,
    )
    assert_equal(
        first
        != _generation(
            "0" * 64,
            UInt64(0),
            input,
            _phase_reference("target", "1" * 64),
            freeze,
        ),
        True,
    )
    var different_freeze = ArtifactReference(
        "freeze_selection",
        freeze.contract_id(),
        freeze.media_type(),
        freeze.path(),
        freeze.byte_count(),
        "1" * 64,
    )
    assert_equal(
        first
        != _generation("0" * 64, UInt64(0), input, target, different_freeze),
        True,
    )


def test_should_publish_exact_outputs_then_report_when_dispatch_succeeds() raises:
    # Given: One reordered request and a consumer executor producing exact bytes.
    var request = _parse(_forward_request())
    var inputs = List[RunnerInputPayload]()
    var dispatch_request = _dispatch_request(request^, inputs^)
    var executor = _TestExecutor()
    var writer = _TestWriter("outputs")
    # When: The runner authenticates, executes, and commits the transaction.
    var result = _dispatch_success(dispatch_request, executor, writer)
    # Then: Canonical identity, one call, and report-last publication are exact.
    assert_equal(executor.calls(), UInt64(1))
    assert_equal(writer.publication_calls(), UInt64(1))
    assert_equal(writer.committed_count(), UInt64(2))
    assert_equal(writer.destination_at(0), "outputs/result.bin")
    assert_equal(writer.destination_at(1), "outputs/report.json")
    assert_equal(writer.is_report_at(0), False)
    assert_equal(writer.is_report_at(1), True)
    assert_equal(result.exit_code(), Int32(0))
    assert_equal(result.report_published(), True)
    assert_equal(result.report_bytes(), writer.payload_at(1))


def test_should_refuse_before_consumers_when_request_identity_is_mutated() raises:
    # Given: A parsed request whose owned DTO is altered after source capture.
    var request = _parse(_forward_request())
    request._request_id = "forged-id"
    var inputs = List[RunnerInputPayload]()
    var dispatch_request = _dispatch_request(request^, inputs^)
    var executor = _TestExecutor()
    var writer = _TestWriter("outputs")
    # When: Dispatch reauthenticates the parser-owned source snapshot.
    var error = _dispatch_refusal(dispatch_request, executor, writer)
    # Then: Mutation is rejected before either consumer-owned port is reached.
    assert_equal(error.identifier(), "invalid_request")
    assert_equal(executor.calls(), UInt64(0))
    assert_equal(writer.publication_calls(), UInt64(0))


def test_should_refuse_before_execution_when_input_digest_mismatches() raises:
    # Given: A declared four-byte input paired with different exact bytes.
    var declared_bytes = _bytes("good")
    var digest = _sha256_hex(declared_bytes)
    var request = _parse(_request_with_input(digest))
    var inputs = List[RunnerInputPayload]()
    inputs.append(RunnerInputPayload(request.inputs()[0], _bytes("evil")))
    var dispatch_request = _dispatch_request(request^, inputs^)
    var executor = _TestExecutor()
    var writer = _TestWriter("outputs")
    # When: Generic dispatch authenticates every input before route execution.
    var error = _dispatch_refusal(dispatch_request, executor, writer)
    # Then: The exact digest refusal leaves both downstream ports untouched.
    assert_equal(error.identifier(), "input_digest_mismatch")
    assert_equal(executor.calls(), UInt64(0))
    assert_equal(writer.publication_calls(), UInt64(0))


def _assert_pre_publication_refusal(mode: UInt8, expected_error: String) raises:
    var request = _parse(_forward_request())
    var inputs = List[RunnerInputPayload]()
    var dispatch_request = _dispatch_request(request^, inputs^)
    var executor = _TestExecutor(mode)
    var writer = _TestWriter("outputs")
    var error = _dispatch_refusal(dispatch_request, executor, writer)
    assert_equal(error.identifier(), expected_error)
    assert_equal(executor.calls(), UInt64(1))
    assert_equal(writer.publication_calls(), UInt64(0))


def test_should_refuse_before_publication_when_report_identity_mismatches() raises:
    # Given: A successful engine result whose report binds another request hash.
    # When: Report authentication runs before publication admission.
    # Then: The invalid result is refused after one execution and before writing.
    _assert_pre_publication_refusal(_BAD_REPORT_DIGEST, "invalid_result")


def test_should_refuse_before_publication_when_output_set_mismatches() raises:
    # Given: An executor result whose output name differs from the declaration.
    # When: The output set crosses generic result authentication.
    # Then: The exact mismatch is refused before the writer is reached.
    _assert_pre_publication_refusal(_BAD_OUTPUT_SET, "output_set_mismatch")


def test_should_refuse_before_publication_when_report_is_noncanonical() raises:
    # Given: An otherwise valid report with one leading noncanonical space.
    # When: Exact report bytes cross RFC 8785 authentication.
    # Then: The invalid result is refused before the writer is reached.
    _assert_pre_publication_refusal(_NONCANONICAL_REPORT, "invalid_result")


def test_should_publish_capability_refusal_when_authority_accepts() raises:
    # Given: One exact registered false-predicate refusal from the executor.
    var request = _parse(_forward_request())
    var inputs = List[RunnerInputPayload]()
    var dispatch_request = _dispatch_request(request^, inputs^)
    var executor = _TestExecutor(_CAPABILITY_REFUSAL)
    var writer = _TestWriter("outputs")
    # When: Dispatch binds the refusal through its consumer-owned authority.
    var result = _dispatch_success(dispatch_request, executor, writer)
    # Then: Exit five has no outputs and publishes exactly one valid report.
    assert_equal(result.exit_code(), Int32(5))
    assert_equal(result.report_published(), True)
    assert_equal(writer.committed_count(), UInt64(1))
    assert_equal(writer.destination_at(0), "outputs/report.json")
    assert_equal(writer.is_report_at(0), True)


def test_should_publish_failed_report_when_not_implemented_route_matches() raises:
    # Given: An operation-not-implemented report naming the reached forward route.
    var request = _parse(_forward_request())
    var inputs = List[RunnerInputPayload]()
    var dispatch_request = _dispatch_request(request^, inputs^)
    var executor = _TestExecutor(_NOT_IMPLEMENTED)
    var writer = _TestWriter("outputs")
    # When: The exact in-band failure reaches result authentication.
    var result = _dispatch_success(dispatch_request, executor, writer)
    # Then: It publishes exactly as an in-band failed report.
    assert_equal(result.exit_code(), Int32(1))
    assert_equal(result.report_published(), True)
    assert_equal(writer.committed_count(), UInt64(1))
    assert_equal(writer.destination_at(0), "outputs/report.json")


def test_should_refuse_report_when_not_implemented_route_mismatches() raises:
    # Given: An operation-not-implemented report naming another engine route.
    # When: The mismatched reached route crosses result authentication.
    # Then: The report is refused before any publication attempt.
    _assert_pre_publication_refusal(_BAD_REACHED_ROUTE, "invalid_result")


def test_should_return_exit_four_without_report_when_publication_fails() raises:
    # Given: A valid engine result and a writer refusing the atomic commit.
    var request = _parse(_forward_request())
    var inputs = List[RunnerInputPayload]()
    var dispatch_request = _dispatch_request(request^, inputs^)
    var executor = _TestExecutor()
    var writer = _TestWriter("outputs", fault=_FAIL_BEFORE_COMMIT)
    # When: The complete authenticated set reaches the writer transaction.
    var result = _dispatch_success(dispatch_request, executor, writer)
    # Then: Process exit four carries no falsely published report or partial set.
    assert_equal(result.exit_code(), Int32(4))
    assert_equal(result.report_published(), False)
    assert_equal(len(result.report_bytes()), 0)
    assert_equal(writer.publication_calls(), UInt64(1))
    assert_equal(writer.committed_count(), UInt64(0))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
