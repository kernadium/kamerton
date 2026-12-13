"""Stable typed refusals for checked PRNG-001 boundaries."""


@fieldwise_init
struct RandomInputError(Equatable, ImplicitlyCopyable):
    """One closed machine-readable random-input refusal."""

    var _variant: UInt8

    comptime unassigned_stream_id = RandomInputError(_variant=1)
    comptime word_offset_out_of_range = RandomInputError(_variant=2)
    comptime lane_out_of_range = RandomInputError(_variant=3)
    comptime word_range_out_of_range = RandomInputError(_variant=4)
    comptime output_length_overflow = RandomInputError(_variant=5)
    comptime output_allocation_failed = RandomInputError(_variant=6)
    comptime random_matrix_ordinal_out_of_range = RandomInputError(_variant=7)
    comptime sampler_attempt_out_of_range = RandomInputError(_variant=8)
    comptime normal_address_arithmetic_overflow = RandomInputError(_variant=9)
    comptime normal_stream_out_of_range = RandomInputError(_variant=10)
    comptime normal_sampler_window_exhausted = RandomInputError(_variant=11)
    comptime strict_normal_math_input_invalid = RandomInputError(_variant=12)
    comptime strict_scalar_semantics_unsupported = RandomInputError(_variant=13)
    comptime parameter_scale_input_not_positive = RandomInputError(_variant=14)
    comptime parameter_scale_factor_not_positive_normal = RandomInputError(
        _variant=15
    )
    comptime parameter_scale_product_out_of_range = RandomInputError(
        _variant=16
    )
    comptime neuron_reset_generation_out_of_range = RandomInputError(
        _variant=17
    )
    comptime neuron_reset_block_counter_out_of_range = RandomInputError(
        _variant=18
    )
    comptime neuron_reset_stream_out_of_range = RandomInputError(_variant=19)

    def identifier(self) -> String:
        # derived: seven-member groups bound private lookup complexity;
        # changing a cutpoint changes grouping, never the closed identifiers.
        if self._variant <= 7:
            return self._identifier_group_zero()
        if self._variant <= 14:
            return self._identifier_group_one()
        return self._identifier_group_two()

    def _identifier_group_zero(self) -> String:
        """Return the stable cross-language refusal identity."""
        if self == Self.unassigned_stream_id:
            return "unassigned_stream_id"
        if self == Self.word_offset_out_of_range:
            return "word_offset_out_of_range"
        if self == Self.lane_out_of_range:
            return "lane_out_of_range"
        if self == Self.word_range_out_of_range:
            return "word_range_out_of_range"
        if self == Self.output_length_overflow:
            return "output_length_overflow"
        if self == Self.output_allocation_failed:
            return "output_allocation_failed"
        if self == Self.random_matrix_ordinal_out_of_range:
            return "random_matrix_ordinal_out_of_range"
        return "unknown_random_input_error"

    def _identifier_group_one(self) -> String:
        """Return the stable cross-language refusal identity."""
        if self == Self.sampler_attempt_out_of_range:
            return "sampler_attempt_out_of_range"
        if self == Self.normal_address_arithmetic_overflow:
            return "normal_address_arithmetic_overflow"
        if self == Self.normal_stream_out_of_range:
            return "normal_stream_out_of_range"
        if self == Self.normal_sampler_window_exhausted:
            return "normal_sampler_window_exhausted"
        if self == Self.strict_normal_math_input_invalid:
            return "strict_normal_math_input_invalid"
        if self == Self.strict_scalar_semantics_unsupported:
            return "strict_scalar_semantics_unsupported"
        if self == Self.parameter_scale_input_not_positive:
            return "parameter_scale_input_not_positive"
        return "unknown_random_input_error"

    def _identifier_group_two(self) -> String:
        """Return the stable cross-language refusal identity."""
        if self == Self.parameter_scale_factor_not_positive_normal:
            return "parameter_scale_factor_not_positive_normal"
        if self == Self.parameter_scale_product_out_of_range:
            return "parameter_scale_product_out_of_range"
        if self == Self.neuron_reset_generation_out_of_range:
            return "neuron_reset_generation_out_of_range"
        if self == Self.neuron_reset_block_counter_out_of_range:
            return "neuron_reset_block_counter_out_of_range"
        if self == Self.neuron_reset_stream_out_of_range:
            return "neuron_reset_stream_out_of_range"
        return "unknown_random_input_error"
