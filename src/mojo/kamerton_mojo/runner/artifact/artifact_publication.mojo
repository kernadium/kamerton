"""Authenticated report-last publication over a platform-neutral writer."""

from std.collections import List

from kamerton_mojo.cryptography.sha256 import _sha256_hex
from kamerton_mojo.runner.artifact.artifact_publication_types import (
    ArtifactPublicationReceipt,
    ArtifactPublicationWriter,
    ArtifactWrite,
    ArtifactWriteReceipt,
    _ARTIFACT_PUBLICATION_ADMISSION,
    AuthenticatedArtifactBytes,
    AuthenticatedArtifactPublication,
)
from kamerton_mojo.runner.errors import ArtifactPublicationError


def _admit_authenticated_artifact(
    destination: String,
    var bytes: List[UInt8],
    expected_sha256: String,
    is_report: Bool,
) raises ArtifactPublicationError -> AuthenticatedArtifactBytes:
    """Capture bytes only after upstream semantic authentication.

    This source-private entry point checks exact-byte identity. Its caller owns
    request/report semantic and canonical-JSON authentication.
    """
    if destination == "":
        raise ArtifactPublicationError.output_set_mismatch
    if is_report and len(bytes) == 0:
        raise ArtifactPublicationError.output_set_mismatch
    var observed_sha256: String
    try:
        observed_sha256 = _sha256_hex(bytes)
    except _:
        raise ArtifactPublicationError.output_set_mismatch
    if observed_sha256 != expected_sha256:
        raise ArtifactPublicationError.output_set_mismatch
    return AuthenticatedArtifactBytes(
        destination,
        bytes^,
        expected_sha256,
        is_report,
        _ARTIFACT_PUBLICATION_ADMISSION,
    )


def _contains_destination_before(
    sources: List[AuthenticatedArtifactBytes],
    end: Int,
    destination: String,
) -> Bool:
    for index in range(end):
        if sources[index].destination() == destination:
            return True
    return False


def _admit_authenticated_publication(
    output_directory: String,
    var outputs: List[AuthenticatedArtifactBytes],
    var report: AuthenticatedArtifactBytes,
) raises ArtifactPublicationError -> AuthenticatedArtifactPublication:
    """Seal one semantically authenticated set into immutable owned bytes."""
    if output_directory == "" or not report.is_report():
        raise ArtifactPublicationError.output_set_mismatch
    for index in range(len(outputs)):
        if outputs[index].is_report():
            raise ArtifactPublicationError.output_set_mismatch
        if _contains_destination_before(
            outputs, index, outputs[index].destination()
        ):
            raise ArtifactPublicationError.output_set_mismatch
    if _contains_destination_before(
        outputs, len(outputs), report.destination()
    ):
        raise ArtifactPublicationError.output_set_mismatch
    return AuthenticatedArtifactPublication(
        output_directory,
        outputs^,
        report^,
        _ARTIFACT_PUBLICATION_ADMISSION,
    )


def _publication_writes(
    publication: AuthenticatedArtifactPublication,
) raises ArtifactPublicationError -> List[ArtifactWrite]:
    var writes = List[ArtifactWrite](capacity=Int(publication.artifact_count()))
    for index in range(Int(publication.artifact_count())):
        var logical_index = UInt64(index)
        writes.append(
            ArtifactWrite(
                publication.destination_at(logical_index),
                publication.bytes_at(logical_index),
                publication.is_report_at(logical_index),
            )
        )
    return writes^


def _validate_publication(
    publication: AuthenticatedArtifactPublication,
) raises ArtifactPublicationError:
    """Revalidate exact bytes and structural invariants before writer access."""
    if publication.output_directory() == "":
        raise ArtifactPublicationError.output_set_mismatch
    for index in range(Int(publication.artifact_count())):
        var logical_index = UInt64(index)
        var destination = publication.destination_at(logical_index)
        var bytes = publication.bytes_at(logical_index)
        var expected_sha256 = publication.sha256_at(logical_index)
        if destination == "":
            raise ArtifactPublicationError.output_set_mismatch
        if publication.is_report_at(logical_index) and len(bytes) == 0:
            raise ArtifactPublicationError.output_set_mismatch
        var observed_sha256: String
        try:
            observed_sha256 = _sha256_hex(bytes)
        except _:
            raise ArtifactPublicationError.output_set_mismatch
        if (
            UInt64(len(bytes)) != publication.byte_count_at(logical_index)
            or observed_sha256 != expected_sha256
        ):
            raise ArtifactPublicationError.output_set_mismatch
        for prior in range(index):
            if publication.destination_at(UInt64(prior)) == destination:
                raise ArtifactPublicationError.output_set_mismatch


def _authenticate_receipts(
    publication: AuthenticatedArtifactPublication,
    receipts: List[ArtifactWriteReceipt],
) raises ArtifactPublicationError:
    if UInt64(len(receipts)) != publication.artifact_count():
        raise ArtifactPublicationError.writer_contract_violation
    for index in range(len(receipts)):
        var logical_index = UInt64(index)
        var receipt = receipts[index]
        if (
            receipt.destination() != publication.destination_at(logical_index)
            or receipt.byte_count() != publication.byte_count_at(logical_index)
            or receipt.sha256() != publication.sha256_at(logical_index)
        ):
            raise ArtifactPublicationError.writer_contract_violation


def publish_artifacts[
    ArtifactWriter: ArtifactPublicationWriter
](
    publication: AuthenticatedArtifactPublication,
    mut writer: ArtifactWriter,
) raises ArtifactPublicationError -> ArtifactPublicationReceipt:
    """Publish authenticated immutable outputs create-once, report last.

    Report serialization and semantic authentication precede this operation;
    this boundary never invents or canonicalizes report bytes.
    """
    _validate_publication(publication)
    for index in range(Int(publication.artifact_count())):
        if writer.artifact_exists(publication.destination_at(UInt64(index))):
            raise ArtifactPublicationError.output_already_exists
    var writes = _publication_writes(publication)
    var receipts = writer.publish_create_once(
        publication.output_directory(), writes^
    )
    _authenticate_receipts(publication, receipts)
    return ArtifactPublicationReceipt(receipts^)
