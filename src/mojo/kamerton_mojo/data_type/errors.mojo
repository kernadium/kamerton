"""Stable typed refusals for data-type facade operations."""


@fieldwise_init
struct DataTypeError(Equatable, ImplicitlyCopyable):
    """One closed machine-readable data-type refusal."""

    var _variant: UInt8

    comptime non_finite_value = DataTypeError(_variant=1)
    comptime unsupported_source_dtype = DataTypeError(_variant=2)
    comptime unsupported_destination_dtype = DataTypeError(_variant=3)
    comptime unknown_element_data_type = DataTypeError(_variant=4)
    comptime unsupported_view = DataTypeError(_variant=5)
    comptime extent_overflow = DataTypeError(_variant=6)

    def identifier(self) -> String:
        """Return the stable cross-language refusal identity."""
        if self == Self.non_finite_value:
            return "non_finite_value"
        if self == Self.unsupported_source_dtype:
            return "unsupported_source_dtype"
        if self == Self.unsupported_destination_dtype:
            return "unsupported_destination_dtype"
        if self == Self.unknown_element_data_type:
            return "unknown_element_data_type"
        if self == Self.unsupported_view:
            return "unsupported_view"
        if self == Self.extent_overflow:
            return "extent_overflow"
        return "unknown_data_type_error"
