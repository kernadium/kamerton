"""Closed semantic element-data-type registry."""

from kamerton_mojo.data_type.errors import DataTypeError


struct ElementDataType(ImplicitlyCopyable):
    """Represent one validated numerical element data type."""

    var _semantic_tag: UInt8  # Implementation-local identity; never a serialized code.

    def __init__(out self, identifier: String) raises DataTypeError:
        if identifier == "fp32":
            self._semantic_tag = 0
        elif identifier == "fp64":
            self._semantic_tag = 1
        elif identifier == "fp16":
            self._semantic_tag = 2
        elif identifier == "bf16":
            self._semantic_tag = 3
        elif identifier == "uint8":
            self._semantic_tag = 4
        elif identifier == "int8":
            self._semantic_tag = 5
        elif identifier == "uint32":
            self._semantic_tag = 6
        elif identifier == "uint64":
            self._semantic_tag = 7
        else:
            raise DataTypeError.unknown_element_data_type

    @staticmethod
    def from_identifier(value: String) raises DataTypeError -> Self:
        return Self(value)

    def identifier(self) -> String:
        if self._semantic_tag == 0:
            return "fp32"
        if self._semantic_tag == 1:
            return "fp64"
        if self._semantic_tag == 2:
            return "fp16"
        if self._semantic_tag == 3:
            return "bf16"
        if self._semantic_tag == 4:
            return "uint8"
        if self._semantic_tag == 5:
            return "int8"
        if self._semantic_tag == 6:
            return "uint32"
        return "uint64"

    def byte_count(self) -> Int:
        if self._semantic_tag == 0 or self._semantic_tag == 6:
            return 4
        if self._semantic_tag == 1 or self._semantic_tag == 7:
            return 8
        if self._semantic_tag == 2 or self._semantic_tag == 3:
            return 2
        return 1
