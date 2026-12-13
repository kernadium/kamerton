"""TensorPack v1 wire-code mapping for semantic element data types."""

from kamerton_mojo.data_type.element_data_type import ElementDataType
from kamerton_mojo.tensorpack.errors import TensorPackError


def _element_data_type_code(
    data_type: ElementDataType,
) raises TensorPackError -> UInt8:
    """Return the closed TensorPack v1 wire code for a semantic data type."""
    var identifier = data_type.identifier()
    if identifier == "fp32":
        return 1
    if identifier == "fp64":
        return 2
    if identifier == "fp16":
        return 3
    if identifier == "bf16":
        return 4
    if identifier == "uint8":
        return 5
    if identifier == "int8":
        return 6
    if identifier == "uint32":
        return 7
    if identifier == "uint64":
        return 8
    raise TensorPackError.invalid_encode_request


def _wire_element_identifier(code: UInt8) raises TensorPackError -> String:
    if code == 1:
        return "fp32"
    if code == 2:
        return "fp64"
    if code == 3:
        return "fp16"
    if code == 4:
        return "bf16"
    if code == 5:
        return "uint8"
    if code == 6:
        return "int8"
    if code == 7:
        return "uint32"
    if code == 8:
        return "uint64"
    raise TensorPackError.invalid_format


def _parse_element_data_type(
    code: UInt8,
) raises TensorPackError -> ElementDataType:
    """Parse one closed TensorPack v1 wire code."""
    var identifier = _wire_element_identifier(code)
    try:
        return ElementDataType.from_identifier(identifier)
    except _:
        raise TensorPackError.invalid_format
