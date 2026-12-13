"""Owned exact-byte values and the platform-neutral publication port."""

from std.collections import List

from kamerton_mojo.runner.errors import ArtifactPublicationError


@fieldwise_init
struct _ArtifactPublicationAdmission(Equatable, ImplicitlyCopyable):
    """Source-private authority issued after upstream semantic checks."""

    var _variant: UInt8


comptime _ARTIFACT_PUBLICATION_ADMISSION = _ArtifactPublicationAdmission(
    _variant=0xA7
)


struct AuthenticatedArtifactBytes(Movable):
    """Immutable bytes whose destination and SHA were authenticated upstream."""

    var _destination: String
    var _bytes: List[UInt8]
    var _sha256: String
    var _is_report: Bool

    def __init__(
        out self,
        destination: String,
        var bytes: List[UInt8],
        sha256: String,
        is_report: Bool,
        admission: _ArtifactPublicationAdmission,
    ) raises ArtifactPublicationError:
        if admission != _ARTIFACT_PUBLICATION_ADMISSION:
            raise ArtifactPublicationError.output_set_mismatch
        self._destination = destination
        self._bytes = bytes^
        self._sha256 = sha256
        self._is_report = is_report

    def destination(self) -> String:
        return self._destination

    def bytes(self) -> List[UInt8]:
        return self._bytes.copy()

    def byte_count(self) -> UInt64:
        return UInt64(len(self._bytes))

    def sha256(self) -> String:
        return self._sha256

    def is_report(self) -> Bool:
        return self._is_report


struct AuthenticatedArtifactPublication(Movable):
    """One upstream-authenticated output set plus its report commit marker."""

    var _output_directory: String
    var _outputs: List[AuthenticatedArtifactBytes]
    var _report: AuthenticatedArtifactBytes

    def __init__(
        out self,
        output_directory: String,
        var outputs: List[AuthenticatedArtifactBytes],
        var report: AuthenticatedArtifactBytes,
        admission: _ArtifactPublicationAdmission,
    ) raises ArtifactPublicationError:
        if admission != _ARTIFACT_PUBLICATION_ADMISSION:
            raise ArtifactPublicationError.output_set_mismatch
        self._output_directory = output_directory
        self._outputs = outputs^
        self._report = report^

    def output_directory(self) -> String:
        return self._output_directory

    def output_count(self) -> UInt64:
        return UInt64(len(self._outputs))

    def artifact_count(self) -> UInt64:
        return self.output_count() + UInt64(1)

    def destination_at(
        self, index: UInt64
    ) raises ArtifactPublicationError -> String:
        if index < self.output_count():
            return self._outputs[Int(index)].destination()
        if index == self.output_count():
            return self._report.destination()
        raise ArtifactPublicationError.output_set_mismatch

    def bytes_at(
        self, index: UInt64
    ) raises ArtifactPublicationError -> List[UInt8]:
        if index < self.output_count():
            return self._outputs[Int(index)].bytes()
        if index == self.output_count():
            return self._report.bytes()
        raise ArtifactPublicationError.output_set_mismatch

    def byte_count_at(
        self, index: UInt64
    ) raises ArtifactPublicationError -> UInt64:
        if index < self.output_count():
            return self._outputs[Int(index)].byte_count()
        if index == self.output_count():
            return self._report.byte_count()
        raise ArtifactPublicationError.output_set_mismatch

    def sha256_at(
        self, index: UInt64
    ) raises ArtifactPublicationError -> String:
        if index < self.output_count():
            return self._outputs[Int(index)].sha256()
        if index == self.output_count():
            return self._report.sha256()
        raise ArtifactPublicationError.output_set_mismatch

    def is_report_at(
        self, index: UInt64
    ) raises ArtifactPublicationError -> Bool:
        if index < self.output_count():
            return False
        if index == self.output_count():
            return True
        raise ArtifactPublicationError.output_set_mismatch


struct ArtifactWrite(Movable):
    """One privately owned exact-byte entry offered to a writer transaction."""

    var _destination: String
    var _bytes: List[UInt8]
    var _is_report: Bool

    def __init__(
        out self,
        destination: String,
        var bytes: List[UInt8],
        is_report: Bool,
    ):
        self._destination = destination
        self._bytes = bytes^
        self._is_report = is_report

    def destination(self) -> String:
        return self._destination

    def bytes(self) -> List[UInt8]:
        return self._bytes.copy()

    def byte_count(self) -> UInt64:
        return UInt64(len(self._bytes))

    def is_report(self) -> Bool:
        return self._is_report


@fieldwise_init
struct ArtifactWriteReceipt(ImplicitlyCopyable):
    """A writer's exact identity for one committed final artifact."""

    var _destination: String
    var _byte_count: UInt64
    var _sha256: String

    def destination(self) -> String:
        return self._destination

    def byte_count(self) -> UInt64:
        return self._byte_count

    def sha256(self) -> String:
        return self._sha256


struct ArtifactPublicationReceipt(Movable):
    """Proof that the complete set and report marker were committed."""

    var _artifacts: List[ArtifactWriteReceipt]

    def __init__(out self, var artifacts: List[ArtifactWriteReceipt]):
        self._artifacts = artifacts^

    def artifact_count(self) -> UInt64:
        return UInt64(len(self._artifacts))

    def artifact_at(
        self, index: UInt64
    ) raises ArtifactPublicationError -> ArtifactWriteReceipt:
        if index >= self.artifact_count():
            raise ArtifactPublicationError.writer_contract_violation
        return self._artifacts[Int(index)]


trait ArtifactPublicationWriter:
    """Consumer-owned adapter for one all-or-none create-once namespace.

    Platform adapters recheck containment and link ancestry, stage and fsync
    temporary siblings, independently reread their identities, and publish
    each destination create-once with the report last. On failure they recover
    only transaction-owned paths or return ``output_cleanup_failed``.
    """

    def artifact_exists(
        self, destination: String
    ) raises ArtifactPublicationError -> Bool:
        """Query the same final-path namespace used by the bulk transaction."""
        ...

    def publish_create_once(
        mut self,
        output_directory: String,
        var writes: List[ArtifactWrite],
    ) raises ArtifactPublicationError -> List[ArtifactWriteReceipt]:
        """Commit all exact writes under the contract above or commit none."""
        ...
