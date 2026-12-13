"""Owned completed-reset tensor, cohort and ledger snapshot payloads."""

from std.collections import List
from kamerton_mojo.configuration.aggregate_records import CohortSlicePayload


struct CompletedResetBinary32Payload(CohortSlicePayload):
    """Owned fp32 bit image plus digest of its little-endian payload."""

    var _bits: List[UInt32]
    var _sha256: String

    def __init__(out self, bits: List[UInt32], sha256: String):
        self._bits = bits.copy()
        self._sha256 = sha256

    def copy(self) -> Self:
        return Self(self._bits, self._sha256)

    def count(self) -> UInt64:
        return UInt64(len(self._bits))

    def bit_at(self, index: UInt64) -> UInt32:
        return self._bits[Int(index)]

    def bits(self) -> List[UInt32]:
        return self._bits.copy()

    def sha256(self) -> String:
        return self._sha256


struct CompletedResetBytePayload(Movable):
    """Owned unsigned-byte image plus digest of those exact bytes."""

    var _bytes: List[UInt8]
    var _sha256: String

    def __init__(out self, bytes: List[UInt8], sha256: String):
        self._bytes = bytes.copy()
        self._sha256 = sha256

    def copy(self) -> Self:
        return Self(self._bytes, self._sha256)

    def count(self) -> UInt64:
        return UInt64(len(self._bytes))

    def byte_at(self, index: UInt64) -> UInt8:
        return self._bytes[Int(index)]

    def bytes(self) -> List[UInt8]:
        return self._bytes.copy()

    def sha256(self) -> String:
        return self._sha256


struct CompletedResetMomentSnapshot(Movable):
    """Closed raw optimizer-moment representation with explicit members."""

    var _representation_id: String
    var _binary32: Optional[CompletedResetBinary32Payload]
    var _codes: Optional[CompletedResetBytePayload]
    var _scales: Optional[CompletedResetBinary32Payload]

    def __init__(
        out self,
        representation_id: String,
        var binary32: Optional[CompletedResetBinary32Payload],
        var codes: Optional[CompletedResetBytePayload],
        var scales: Optional[CompletedResetBinary32Payload],
    ):
        self._representation_id = representation_id
        self._binary32 = binary32^
        self._codes = codes^
        self._scales = scales^

    @staticmethod
    def binary32(bits: List[UInt32], sha256: String) -> Self:
        var payload = CompletedResetBinary32Payload(bits, sha256)
        var binary = Optional[CompletedResetBinary32Payload](payload^)
        var codes = Optional[CompletedResetBytePayload]()
        var scales = Optional[CompletedResetBinary32Payload]()
        return Self("binary32", binary^, codes^, scales^)

    @staticmethod
    def blockwise_q8(
        codes: List[UInt8],
        codes_sha256: String,
        scales: List[UInt32],
        scales_sha256: String,
    ) -> Self:
        var code_payload = CompletedResetBytePayload(codes, codes_sha256)
        var scale_payload = CompletedResetBinary32Payload(scales, scales_sha256)
        var binary = Optional[CompletedResetBinary32Payload]()
        var code_member = Optional[CompletedResetBytePayload](code_payload^)
        var scale_member = Optional[CompletedResetBinary32Payload](
            scale_payload^
        )
        return Self("blockwise_q8", binary^, code_member^, scale_member^)

    def copy(self) -> Self:
        var binary = Optional[CompletedResetBinary32Payload]()
        var codes = Optional[CompletedResetBytePayload]()
        var scales = Optional[CompletedResetBinary32Payload]()
        if self._binary32:
            var payload = self._binary32.value().copy()
            binary = Optional[CompletedResetBinary32Payload](payload^)
        if self._codes:
            var payload = self._codes.value().copy()
            codes = Optional[CompletedResetBytePayload](payload^)
        if self._scales:
            var payload = self._scales.value().copy()
            scales = Optional[CompletedResetBinary32Payload](payload^)
        return Self(self._representation_id, binary^, codes^, scales^)

    def representation_id(self) -> String:
        return self._representation_id

    def has_binary32(self) -> Bool:
        return Bool(self._binary32)

    def binary32_payload(self) -> CompletedResetBinary32Payload:
        return self._binary32.value().copy()

    def has_codes(self) -> Bool:
        return Bool(self._codes)

    def codes_payload(self) -> CompletedResetBytePayload:
        return self._codes.value().copy()

    def has_scales(self) -> Bool:
        return Bool(self._scales)

    def scales_payload(self) -> CompletedResetBinary32Payload:
        return self._scales.value().copy()


struct CompletedResetParameterSnapshot(Movable):
    """One graph-ordered parameter with both raw optimizer moments."""

    var _canonical_name: String
    var _dimensions: List[UInt64]
    var _parameter: CompletedResetBinary32Payload
    var _first_moment: CompletedResetMomentSnapshot
    var _second_moment: CompletedResetMomentSnapshot

    def __init__(
        out self,
        canonical_name: String,
        dimensions: List[UInt64],
        var parameter: CompletedResetBinary32Payload,
        var first_moment: CompletedResetMomentSnapshot,
        var second_moment: CompletedResetMomentSnapshot,
    ):
        self._canonical_name = canonical_name
        self._dimensions = dimensions.copy()
        self._parameter = parameter^
        self._first_moment = first_moment^
        self._second_moment = second_moment^

    def copy(self) -> Self:
        var parameter = self._parameter.copy()
        var first = self._first_moment.copy()
        var second = self._second_moment.copy()
        return Self(
            self._canonical_name,
            self._dimensions,
            parameter^,
            first^,
            second^,
        )

    def canonical_name(self) -> String:
        return self._canonical_name

    def dimensions(self) -> List[UInt64]:
        return self._dimensions.copy()

    def parameter(self) -> CompletedResetBinary32Payload:
        return self._parameter.copy()

    def first_moment(self) -> CompletedResetMomentSnapshot:
        return self._first_moment.copy()

    def second_moment(self) -> CompletedResetMomentSnapshot:
        return self._second_moment.copy()


struct CompletedResetCohortSnapshot(Movable):
    """Exact OPT-AGE-001 cohort products plus independent update receipt."""

    var _first_beta_product: CompletedResetBinary32Payload
    var _second_beta_product: CompletedResetBinary32Payload
    var _update_count: UInt64

    def __init__(
        out self,
        var first_beta_product: CompletedResetBinary32Payload,
        var second_beta_product: CompletedResetBinary32Payload,
        update_count: UInt64,
    ):
        self._first_beta_product = first_beta_product^
        self._second_beta_product = second_beta_product^
        self._update_count = update_count

    def copy(self) -> Self:
        var first = self._first_beta_product.copy()
        var second = self._second_beta_product.copy()
        return Self(first^, second^, self._update_count)

    def first_beta_product(self) -> CompletedResetBinary32Payload:
        return self._first_beta_product.copy()

    def second_beta_product(self) -> CompletedResetBinary32Payload:
        return self._second_beta_product.copy()

    def update_count(self) -> UInt64:
        return self._update_count


@fieldwise_init
struct CompletedResetLedgerEntrySnapshot(Equatable, ImplicitlyCopyable):
    var _block_number: Int32
    var _intermediate_index: Int32
    var _reset_generation: UInt32

    def block_number(self) -> Int32:
        return self._block_number

    def intermediate_index(self) -> Int32:
        return self._intermediate_index

    def reset_generation(self) -> UInt32:
        return self._reset_generation


struct CompletedResetLedgerSnapshot(Movable):
    """Sparse ledger fields plus authenticated canonical bytes."""

    var _initialization_identity_sha256: String
    var _entries: List[CompletedResetLedgerEntrySnapshot]
    var _canonical_payload: List[UInt8]
    var _payload_sha256: String

    def __init__(
        out self,
        initialization_identity_sha256: String,
        entries: List[CompletedResetLedgerEntrySnapshot],
        canonical_payload: List[UInt8],
        payload_sha256: String,
    ):
        self._initialization_identity_sha256 = initialization_identity_sha256
        self._entries = entries.copy()
        self._canonical_payload = canonical_payload.copy()
        self._payload_sha256 = payload_sha256

    def copy(self) -> Self:
        return Self(
            self._initialization_identity_sha256,
            self._entries,
            self._canonical_payload,
            self._payload_sha256,
        )

    def initialization_identity_sha256(self) -> String:
        return self._initialization_identity_sha256

    def entry_count(self) -> UInt64:
        return UInt64(len(self._entries))

    def entry_at(self, index: UInt64) -> CompletedResetLedgerEntrySnapshot:
        return self._entries[Int(index)]

    def canonical_payload(self) -> List[UInt8]:
        return self._canonical_payload.copy()

    def payload_sha256(self) -> String:
        return self._payload_sha256
