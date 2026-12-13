"""Fresh atomic rank-generic direct tensor conversion."""

from std.memory import bitcast

from kamerton_mojo.data_type.element_data_type import ElementDataType
from kamerton_mojo.data_type.errors import DataTypeError
from kamerton_mojo.data_type.scalar_conversion import convert_scalar
from kamerton_mojo.data_type.finite_values import (
    _validate_bfloat16_bits,
    _validate_binary32_bits,
    validate_finite,
)
from kamerton_mojo.data_type.tensor_view import TensorView, TensorViewClass
from kamerton_mojo.data_type.tensor_extent import TensorExtent


comptime _BINARY32_ROUTE = "fp64_to_fp32_direct_rne_v1"
comptime _BFLOAT16_ROUTE = "fp64_to_bf16_direct_rne_v1"


struct TensorConversionResult(Movable):
    """Complete result published only after every element is admitted."""

    var _destination: TensorView
    var _executed_route: String

    def __init__(out self, var destination: TensorView, executed_route: String):
        self._destination = destination^
        self._executed_route = executed_route

    def destination_storage_bits(self) -> List[UInt64]:
        return self._destination.storage_bits()

    def destination_shape_dimensions(self) -> List[UInt64]:
        return self._destination.shape_dimensions()

    def destination_data_type(self) -> ElementDataType:
        return self._destination.element_data_type()

    def destination_storage_identity(self) -> String:
        return self._destination.storage_identity()

    def destination_view_class(self) -> TensorViewClass:
        return self._destination.view_class()

    def executed_route(self) -> String:
        return self._executed_route

    def materialization_count(self) -> UInt64:
        return 0


def convert_tensor(
    source: TensorView, destination_data_type: ElementDataType
) raises DataTypeError -> TensorConversionResult:
    """Convert logical fp64 elements into one fresh contiguous destination."""

    if source.element_data_type().identifier() != "fp64":
        raise DataTypeError.unsupported_source_dtype
    var destination_identifier = destination_data_type.identifier()
    if destination_identifier != "fp32" and destination_identifier != "bf16":
        raise DataTypeError.unsupported_destination_dtype
    var element_count = source.element_count()
    if element_count > UInt64(Int.MAX):
        raise DataTypeError.extent_overflow
    var destination_storage = List[UInt64](capacity=Int(element_count))
    for logical_index in range(Int(element_count)):
        var source_bits = source.logical_bits(UInt64(logical_index))
        validate_finite(bitcast[DType.float64](source_bits))
        var destination_bits = convert_scalar(
            source_bits,
            source.element_data_type(),
            destination_data_type,
        )
        if destination_identifier == "fp32":
            _validate_binary32_bits(UInt32(destination_bits))
        else:
            _validate_bfloat16_bits(UInt16(destination_bits))
        destination_storage.append(destination_bits)
    var destination_shape: TensorExtent
    try:
        destination_shape = TensorExtent(source.shape_dimensions())
    except _:
        raise DataTypeError.extent_overflow
    var destination = TensorView.contiguous(
        destination_storage^,
        destination_shape.dimensions(),
        destination_data_type,
    )
    return TensorConversionResult(
        destination^,
        _BINARY32_ROUTE if destination_identifier
        == "fp32" else _BFLOAT16_ROUTE,
    )
