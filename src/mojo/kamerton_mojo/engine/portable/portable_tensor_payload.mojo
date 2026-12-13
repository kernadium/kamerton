"""Engine-owned plain payload port; TensorPack grammar stays in the engine core.

MAX adapters retain only copied name/dtype/dimensions/stored-byte values. This
port carries no serializer object, device handle, rounding or graph evaluation.
It is used only at explicit snapshot/cache/gradient ingress or egress, never
between resident training steps.
"""

from kamerton_mojo.data_type import ElementDataType
from kamerton_mojo.tensorpack import TensorRecord


struct PortableTensorPayload(Movable):
    """Validated copied transport values, not an alias or re-export of TensorRecord."""

    var _canonical_name: String
    var _element: ElementDataType
    var _dimensions: List[UInt64]
    var _count: UInt64
    var _stored_bytes: List[UInt8]

    def __init__(
        out self,
        name: String,
        element: ElementDataType,
        dimensions: List[UInt64],
        stored_bytes: List[UInt8],
    ) raises:
        # Existing name/shape/byte-extent grammar remains the sole authority.
        var admitted: TensorRecord
        try:
            admitted = TensorRecord(name, element, dimensions, stored_bytes)
        except error:
            raise Error(error.identifier())
        self._canonical_name = admitted.name()
        self._element = admitted.element_data_type()
        self._dimensions = admitted.shape()
        self._count = admitted.element_count()
        self._stored_bytes = admitted.payload()

    def copy(self) raises -> Self:
        return Self(
            self._canonical_name,
            self._element,
            self._dimensions,
            self._stored_bytes,
        )

    def name(self) -> String:
        return self._canonical_name

    def element_data_type(self) -> ElementDataType:
        return self._element

    def shape(self) -> List[UInt64]:
        return self._dimensions.copy()

    def element_count(self) -> UInt64:
        return self._count

    def payload(self) -> List[UInt8]:
        return self._stored_bytes.copy()


def portable_tensor_payloads(
    source: List[TensorRecord],
) raises -> List[PortableTensorPayload]:
    """Engine/runner boundary after existing authenticated TensorPack decoding."""
    var result = List[PortableTensorPayload](capacity=len(source))
    for index in range(len(source)):
        ref record = source[index]
        result.append(
            PortableTensorPayload(
                record.name(),
                record.element_data_type(),
                record.shape(),
                record.payload(),
            )
        )
    return result^


def _tensor_pack_records(
    source: List[PortableTensorPayload],
) raises -> List[TensorRecord]:
    """Only engine-core serializers consume this private conversion."""
    var result = List[TensorRecord](capacity=len(source))
    for index in range(len(source)):
        ref value = source[index]
        try:
            result.append(
                TensorRecord(
                    value.name(),
                    value.element_data_type(),
                    value.shape(),
                    value.payload(),
                )
            )
        except error:
            raise Error(error.identifier())
    return result^
