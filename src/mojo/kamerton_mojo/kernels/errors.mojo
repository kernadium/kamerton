"""Stable typed refusals for logical kernel operations."""


@fieldwise_init
struct KernelError(Equatable, ImplicitlyCopyable):
    """One closed machine-readable logical-kernel refusal."""

    var _variant: UInt8

    comptime rank_mismatch = KernelError(_variant=1)
    comptime shared_dimension_mismatch = KernelError(_variant=2)
    comptime extent_overflow = KernelError(_variant=3)
    comptime unsupported_view_or_dtype = KernelError(_variant=4)
    comptime non_finite = KernelError(_variant=5)
    comptime dimension_mismatch = KernelError(_variant=6)
    comptime invalid_epsilon = KernelError(_variant=7)
    comptime stale_or_missing_cache = KernelError(_variant=8)
    comptime shape_mismatch = KernelError(_variant=9)
    comptime empty_shape = KernelError(_variant=10)
    comptime element_count_overflow = KernelError(_variant=11)
    comptime class_index_out_of_range = KernelError(_variant=12)
    comptime unsupported_source_dtype = KernelError(_variant=13)
    comptime unsupported_destination_dtype = KernelError(_variant=14)
    comptime unsupported_view = KernelError(_variant=15)
    comptime prediction_requires_weights_only = KernelError(_variant=16)
    comptime incomplete_forward_work = KernelError(_variant=17)

    def identifier(self) -> String:
        # derived: seven-member groups bound private lookup complexity;
        # changing a cutpoint changes grouping, never the closed identifiers.
        if self._variant <= 7:
            return self._identifier_group_zero()
        if self._variant <= 14:
            return self._identifier_group_one()
        return self._identifier_group_two()

    def _identifier_group_zero(self) -> String:
        if self == Self.rank_mismatch:
            return "rank_mismatch"
        if self == Self.shared_dimension_mismatch:
            return "shared_dimension_mismatch"
        if self == Self.extent_overflow:
            return "extent_overflow"
        if self == Self.unsupported_view_or_dtype:
            return "unsupported_view_or_dtype"
        if self == Self.non_finite:
            return "non_finite"
        if self == Self.dimension_mismatch:
            return "dimension_mismatch"
        if self == Self.invalid_epsilon:
            return "invalid_epsilon"
        return "unknown_kernel_error"

    def _identifier_group_one(self) -> String:
        if self == Self.stale_or_missing_cache:
            return "stale_or_missing_cache"
        if self == Self.shape_mismatch:
            return "shape_mismatch"
        if self == Self.empty_shape:
            return "empty_shape"
        if self == Self.element_count_overflow:
            return "element_count_overflow"
        if self == Self.class_index_out_of_range:
            return "class_index_out_of_range"
        if self == Self.unsupported_source_dtype:
            return "unsupported_source_dtype"
        if self == Self.unsupported_destination_dtype:
            return "unsupported_destination_dtype"
        return "unknown_kernel_error"

    def _identifier_group_two(self) -> String:
        if self == Self.unsupported_view:
            return "unsupported_view"
        if self == Self.prediction_requires_weights_only:
            return "prediction_requires_weights_only"
        if self == Self.incomplete_forward_work:
            return "incomplete_forward_work"
        return "unknown_kernel_error"
