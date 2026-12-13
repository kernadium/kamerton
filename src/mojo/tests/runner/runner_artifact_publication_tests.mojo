"""BDD coverage for authenticated report-last artifact publication."""

from std.collections import List
from std.testing import assert_equal, TestSuite

from kamerton_mojo.cryptography.sha256 import _sha256_hex
from kamerton_mojo.optimizer import OptimizerStateArtifactPayloads
from kamerton_mojo.runner import (
    ArtifactPublicationError,
    ArtifactPublicationReceipt,
    ArtifactWriteReceipt,
    AuthenticatedArtifactBytes,
    AuthenticatedArtifactPublication,
    publish_artifacts,
)
from kamerton_mojo.runner.artifact.artifact_publication import (
    _admit_authenticated_artifact,
    _admit_authenticated_publication,
)
from kamerton_mojo.runner.optimizer.optimizer_parameter_artifacts import (
    checkpoint_output_bytes,
)
from tests.byte_support import _bytes
from tests.runner.runner_artifact_writer_support import (
    _CORRUPT_RECEIPT,
    _FAIL_BEFORE_COMMIT,
    _TestWriter,
)


def _source(
    destination: String, value: String, is_report: Bool = False
) raises -> AuthenticatedArtifactBytes:
    var bytes = _bytes(value)
    var digest = _sha256_hex(bytes)
    return _admit_source(destination, bytes^, digest, is_report)


def _admit_source(
    destination: String,
    var bytes: List[UInt8],
    digest: String,
    is_report: Bool,
) raises -> AuthenticatedArtifactBytes:
    try:
        return _admit_authenticated_artifact(
            destination, bytes^, digest, is_report
        )
    except error:
        raise Error(
            "unexpected_artifact_admission_refusal:" + error.identifier()
        )


def _admit_publication(
    output_directory: String,
    var outputs: List[AuthenticatedArtifactBytes],
    var report: AuthenticatedArtifactBytes,
) raises -> AuthenticatedArtifactPublication:
    try:
        return _admit_authenticated_publication(
            output_directory, outputs^, report^
        )
    except error:
        raise Error(
            "unexpected_publication_admission_refusal:" + error.identifier()
        )


def _publication() raises -> AuthenticatedArtifactPublication:
    var outputs = List[AuthenticatedArtifactBytes]()
    outputs.append(_source("out/first.bin", "first"))
    outputs.append(_source("out/second.bin", "second"))
    var report = _source("out/report.json", '{"status":"success"}', True)
    return _admit_publication("out", outputs^, report^)


def _publish_refusal(
    publication: AuthenticatedArtifactPublication, mut writer: _TestWriter
) raises -> ArtifactPublicationError:
    try:
        _ = publish_artifacts(publication, writer)
    except error:
        return error
    raise Error("artifact publication was not refused")


def _admission_refusal(
    destination: String,
    var bytes: List[UInt8],
    digest: String,
    is_report: Bool,
) raises -> ArtifactPublicationError:
    try:
        _ = _admit_authenticated_artifact(
            destination, bytes^, digest, is_report
        )
    except error:
        return error
    raise Error("artifact source admission was not refused")


def _publication_admission_refusal(
    var outputs: List[AuthenticatedArtifactBytes],
    var report: AuthenticatedArtifactBytes,
) raises -> ArtifactPublicationError:
    try:
        _ = _admit_authenticated_publication("out", outputs^, report^)
    except error:
        return error
    raise Error("artifact publication-set admission was not refused")


def _publish(
    publication: AuthenticatedArtifactPublication, mut writer: _TestWriter
) raises -> ArtifactPublicationReceipt:
    try:
        return publish_artifacts(publication, writer)
    except error:
        raise Error(
            "unexpected_artifact_publication_refusal:" + error.identifier()
        )


def _receipt_at(
    receipt: ArtifactPublicationReceipt, index: UInt64
) raises -> ArtifactWriteReceipt:
    try:
        return receipt.artifact_at(index)
    except error:
        raise Error(
            "unexpected_publication_receipt_refusal:" + error.identifier()
        )


def test_should_publish_outputs_before_report_once_when_bytes_are_authenticated() raises:
    # Given: An upstream-authenticated immutable two-output set and empty writer.
    var publication = _publication()
    var writer = _TestWriter("out")
    # When: The public operation crosses the platform-neutral transaction port.
    var receipt = _publish(publication, writer)
    # Then: One transaction preserves order, identities, and report-last commit.
    assert_equal(writer.publication_calls(), UInt64(1))
    assert_equal(writer.committed_count(), UInt64(3))
    assert_equal(writer.destination_at(0), "out/first.bin")
    assert_equal(writer.destination_at(1), "out/second.bin")
    assert_equal(writer.destination_at(2), "out/report.json")
    assert_equal(writer.is_report_at(0), False)
    assert_equal(writer.is_report_at(1), False)
    assert_equal(writer.is_report_at(2), True)
    assert_equal(writer.payload_at(0), _bytes("first"))
    assert_equal(receipt.artifact_count(), UInt64(3))
    assert_equal(_receipt_at(receipt, 2).destination(), "out/report.json")


def test_should_own_bytes_before_publication_when_caller_storage_is_mutated() raises:
    # Given: Caller-owned bytes copied across the source-private auth boundary.
    var caller_bytes = _bytes("stable")
    var digest = _sha256_hex(caller_bytes)
    var output = _admit_source(
        "out/result.bin", caller_bytes.copy(), digest, False
    )
    var outputs = List[AuthenticatedArtifactBytes]()
    outputs.append(output^)
    var report = _source("out/report.json", "{}", True)
    var publication = _admit_publication("out", outputs^, report^)
    caller_bytes[0] = UInt8(ord("X"))
    var writer = _TestWriter("out")
    # When: Publication occurs after the caller mutates its original buffer.
    _ = _publish(publication, writer)
    # Then: The committed bytes retain the authenticated identity.
    assert_equal(writer.payload_at(0), _bytes("stable"))
    assert_equal(_sha256_hex(writer.payload_at(0)), digest)


def test_should_publish_report_commit_marker_when_outcome_has_no_artifacts() raises:
    # Given: An authenticated non-success outcome with no declared artifacts.
    var outputs = List[AuthenticatedArtifactBytes]()
    var report = _source("out/report.json", '{"status":"failed"}', True)
    var publication = _admit_publication("out", outputs^, report^)
    var writer = _TestWriter("out")
    # When: The report-only publication crosses the same transaction port.
    var receipt = _publish(publication, writer)
    # Then: Exactly the nonempty report is committed and authenticated.
    assert_equal(writer.publication_calls(), UInt64(1))
    assert_equal(writer.committed_count(), UInt64(1))
    assert_equal(writer.destination_at(0), "out/report.json")
    assert_equal(writer.is_report_at(0), True)
    assert_equal(receipt.artifact_count(), UInt64(1))


def test_should_preflight_all_destinations_when_later_output_path_is_occupied() raises:
    # Given: One complete set whose second output destination is occupied.
    var publication = _publication()
    var writer = _TestWriter("out", occupied="out/second.bin")
    # When: The public operation preflights the common create-once namespace.
    var error = _publish_refusal(publication, writer)
    # Then: Nothing reaches the bulk transaction and prior bytes are untouched.
    assert_equal(error.identifier(), "output_already_exists")
    assert_equal(error.exit_code(), Int32(4))
    assert_equal(writer.publication_calls(), UInt64(0))
    assert_equal(writer.committed_count(), UInt64(0))


def test_should_leave_no_visible_subset_when_bulk_commit_refuses() raises:
    # Given: A writer whose atomic transaction fails before publication.
    var publication = _publication()
    var writer = _TestWriter("out", fault=_FAIL_BEFORE_COMMIT)
    # When: The exact set reaches the writer-owned staging boundary.
    var error = _publish_refusal(publication, writer)
    # Then: The typed exit-four refusal exposes no partial artifact set.
    assert_equal(error.identifier(), "output_commit_failed")
    assert_equal(writer.publication_calls(), UInt64(1))
    assert_equal(writer.committed_count(), UInt64(0))


def test_should_reject_when_receipts_or_source_identities_are_forged() raises:
    # Given: A writer forging a receipt and bytes with a forged source digest.
    var publication = _publication()
    var corrupt_writer = _TestWriter("out", fault=_CORRUPT_RECEIPT)
    var receipt_error = _publish_refusal(publication, corrupt_writer)
    var bytes = _bytes("payload")
    # When: Both identities cross their respective trust boundaries.
    var source_error = _admission_refusal(
        "out/forged.bin", bytes^, "0" * 64, False
    )
    # Then: Both boundary defects refuse without a false completion receipt.
    assert_equal(receipt_error.identifier(), "writer_contract_violation")
    assert_equal(source_error.identifier(), "output_set_mismatch")


def test_should_reject_when_output_and_report_destinations_collide() raises:
    # Given: Authenticated output and report bytes targeting the same final path.
    var outputs = List[AuthenticatedArtifactBytes]()
    outputs.append(_source("out/shared.bin", "payload"))
    var report = _source("out/shared.bin", "{}", True)
    # When: The complete set crosses source-private admission.
    var error = _publication_admission_refusal(outputs^, report^)
    # Then: The collision refuses before any writer can observe it.
    assert_equal(error.identifier(), "output_set_mismatch")


def _checkpoint_payloads() raises -> OptimizerStateArtifactPayloads:
    try:
        return OptimizerStateArtifactPayloads(
            _bytes("descriptor"),
            _bytes("tensorpack"),
            _bytes("ledger"),
        )
    except error:
        raise Error(
            "unexpected_checkpoint_payload_refusal:" + error.identifier()
        )


def _checkpoint_bytes(
    parameter_bytes: List[UInt8],
    saved: OptimizerStateArtifactPayloads,
    name: String,
    refusal: String,
) raises -> List[UInt8]:
    try:
        return checkpoint_output_bytes(parameter_bytes, saved, name, refusal)
    except error:
        raise Error("unexpected_checkpoint_output_refusal:" + error.message())


def _checkpoint_refusal(
    parameter_bytes: List[UInt8],
    saved: OptimizerStateArtifactPayloads,
    name: String,
    refusal: String,
) raises -> Tuple[Int32, String]:
    try:
        _ = checkpoint_output_bytes(parameter_bytes, saved, name, refusal)
    except error:
        return (error.exit_code(), error.message())
    raise Error("checkpoint output refusal did not occur")


def test_should_map_checkpoint_outputs_when_declaration_is_known() raises:
    # Given: Canonical parameter and optimizer-state checkpoint payloads.
    var parameter_bytes = _bytes("parameters")
    var saved = _checkpoint_payloads()
    # When: Each closed checkpoint output role is requested by name.
    var parameters = _checkpoint_bytes(
        parameter_bytes, saved, "next_parameters", "unknown_output"
    )
    var descriptor = _checkpoint_bytes(
        parameter_bytes, saved, "next_optimizer_state", "unknown_output"
    )
    var tensorpack = _checkpoint_bytes(
        parameter_bytes,
        saved,
        "next_optimizer_state_tensorpack",
        "unknown_output",
    )
    var ledger = _checkpoint_bytes(
        parameter_bytes, saved, "next_neuron_reset_ledger", "unknown_output"
    )
    # Then: Every role resolves to an owned copy of its exact member bytes.
    assert_equal(parameters, _bytes("parameters"))
    assert_equal(descriptor, _bytes("descriptor"))
    assert_equal(tensorpack, _bytes("tensorpack"))
    assert_equal(ledger, _bytes("ledger"))


def test_should_refuse_checkpoint_output_when_declaration_is_unknown() raises:
    # Given: Canonical checkpoint payloads and an undeclared output role.
    var parameter_bytes = _bytes("parameters")
    var saved = _checkpoint_payloads()
    # When: The shared checkpoint mapper evaluates the unknown output role.
    var refusal = _checkpoint_refusal(
        parameter_bytes, saved, "unexpected_role", "unknown_train_output"
    )
    # Then: An exit-two usage failure preserves the verb-specific identifier.
    assert_equal(refusal[0], Int32(2))
    assert_equal(refusal[1], "unknown_train_output")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
