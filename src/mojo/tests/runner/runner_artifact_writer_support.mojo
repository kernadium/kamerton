"""Recording artifact writer shared by the publication and dispatch tests."""

from std.collections import List
from kamerton_mojo.cryptography.sha256 import _sha256_hex
from kamerton_mojo.runner.artifact.artifact_publication_types import (
    ArtifactPublicationWriter,
    ArtifactWrite,
    ArtifactWriteReceipt,
)
from kamerton_mojo.runner.errors import ArtifactPublicationError


comptime _FAIL_BEFORE_COMMIT = UInt8(1)
comptime _CORRUPT_RECEIPT = UInt8(2)


struct _TestWriter(ArtifactPublicationWriter, Movable):
    """Records the writes committed into one expected output directory."""

    var _output_directory: String
    var _occupied: String
    var _fault: UInt8
    var _publication_calls: UInt64
    var _destinations: List[String]
    var _payloads: List[List[UInt8]]
    var _report_flags: List[Bool]

    def __init__(
        out self,
        output_directory: String,
        occupied: String = "",
        fault: UInt8 = UInt8(0),
    ):
        self._output_directory = output_directory
        self._occupied = occupied
        self._fault = fault
        self._publication_calls = 0
        self._destinations = List[String]()
        self._payloads = List[List[UInt8]]()
        self._report_flags = List[Bool]()

    def artifact_exists(
        self, destination: String
    ) raises ArtifactPublicationError -> Bool:
        return self._occupied != "" and destination == self._occupied

    def publish_create_once(
        mut self,
        output_directory: String,
        var writes: List[ArtifactWrite],
    ) raises ArtifactPublicationError -> List[ArtifactWriteReceipt]:
        self._publication_calls += 1
        if output_directory != self._output_directory:
            raise ArtifactPublicationError.path_escape
        if self._fault == _FAIL_BEFORE_COMMIT:
            raise ArtifactPublicationError.output_commit_failed
        var receipts = List[ArtifactWriteReceipt](capacity=len(writes))
        for index in range(len(writes)):
            var bytes = writes[index].bytes()
            var digest: String
            try:
                digest = _sha256_hex(bytes)
            except _:
                raise ArtifactPublicationError.output_commit_failed
            self._destinations.append(writes[index].destination())
            self._payloads.append(bytes^)
            self._report_flags.append(writes[index].is_report())
            receipts.append(
                ArtifactWriteReceipt(
                    _destination=writes[index].destination(),
                    _byte_count=writes[index].byte_count(),
                    _sha256=(
                        "0" * 64 if self._fault == _CORRUPT_RECEIPT
                        and index == 0 else digest
                    ),
                )
            )
        return receipts^

    def publication_calls(self) -> UInt64:
        return self._publication_calls

    def committed_count(self) -> UInt64:
        return UInt64(len(self._destinations))

    def destination_at(self, index: Int) -> String:
        return self._destinations[index]

    def payload_at(self, index: Int) -> List[UInt8]:
        return self._payloads[index].copy()

    def is_report_at(self, index: Int) -> Bool:
        return self._report_flags[index]
