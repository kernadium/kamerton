"""Stable typed refusals for engine-owned state transitions."""


@fieldwise_init
struct ParameterInitializationError(Equatable, ImplicitlyCopyable):
    """One closed parameter-generation or registry failure class."""

    var _variant: UInt8

    comptime configuration = ParameterInitializationError(_variant=1)
    comptime random_matrix_ordinal_out_of_range = ParameterInitializationError(
        _variant=2
    )
    comptime sampler_attempt_out_of_range = ParameterInitializationError(
        _variant=3
    )
    comptime normal_address_arithmetic_overflow = ParameterInitializationError(
        _variant=4
    )
    comptime normal_stream_out_of_range = ParameterInitializationError(
        _variant=5
    )
    comptime normal_sampler_window_exhausted = ParameterInitializationError(
        _variant=6
    )
    comptime strict_normal_math_input_invalid = ParameterInitializationError(
        _variant=7
    )
    comptime strict_scalar_semantics_unsupported = ParameterInitializationError(
        _variant=8
    )
    comptime parameter_scale_input_not_positive = ParameterInitializationError(
        _variant=9
    )
    comptime parameter_scale_factor_not_positive_normal = (
        ParameterInitializationError(_variant=10)
    )
    comptime parameter_scale_product_out_of_range = ParameterInitializationError(
        _variant=11
    )
    comptime extent_unrepresentable = ParameterInitializationError(_variant=12)
    comptime allocation_failed = ParameterInitializationError(_variant=13)
    comptime non_finite_value = ParameterInitializationError(_variant=14)
    comptime plan_mismatch = ParameterInitializationError(_variant=15)
    comptime parameter_not_found = ParameterInitializationError(_variant=16)
    comptime index_out_of_range = ParameterInitializationError(_variant=17)

    def identifier(self) -> String:
        if self._variant <= 7:
            return self._identifier_group_zero()
        if self._variant <= 14:
            return self._identifier_group_one()
        return self._identifier_group_two()

    def _identifier_group_zero(self) -> String:
        if self == Self.configuration:
            return "configuration"
        if self == Self.random_matrix_ordinal_out_of_range:
            return "random_matrix_ordinal_out_of_range"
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
        return "unknown_parameter_initialization_error"

    def _identifier_group_one(self) -> String:
        if self == Self.strict_scalar_semantics_unsupported:
            return "strict_scalar_semantics_unsupported"
        if self == Self.parameter_scale_input_not_positive:
            return "parameter_scale_input_not_positive"
        if self == Self.parameter_scale_factor_not_positive_normal:
            return "parameter_scale_factor_not_positive_normal"
        if self == Self.parameter_scale_product_out_of_range:
            return "parameter_scale_product_out_of_range"
        if self == Self.extent_unrepresentable:
            return "extent_unrepresentable"
        if self == Self.allocation_failed:
            return "allocation_failed"
        if self == Self.non_finite_value:
            return "non_finite_value"
        return "unknown_parameter_initialization_error"

    def _identifier_group_two(self) -> String:
        if self == Self.plan_mismatch:
            return "plan_mismatch"
        if self == Self.parameter_not_found:
            return "parameter_not_found"
        if self == Self.index_out_of_range:
            return "index_out_of_range"
        return "unknown_parameter_initialization_error"


@fieldwise_init
struct EngineStateError(Equatable, ImplicitlyCopyable):
    """One closed engine-state artifact, inventory, or adoption failure."""

    var _variant: UInt8

    comptime invalid_state_artifact = EngineStateError(_variant=1)
    comptime state_byte_count_mismatch = EngineStateError(_variant=2)
    comptime state_resource_overflow = EngineStateError(_variant=3)
    comptime parameter_inventory_mismatch = EngineStateError(_variant=4)
    comptime parameter_materialization = EngineStateError(_variant=5)
    comptime parameter_generation_mismatch = EngineStateError(_variant=6)
    comptime invalid_format = EngineStateError(_variant=7)
    comptime invalid_expected_sha256 = EngineStateError(_variant=8)
    comptime complete_file_sha256_mismatch = EngineStateError(_variant=9)
    comptime file_resource_budget_exceeded = EngineStateError(_variant=10)
    comptime tensor_count_resource_budget_exceeded = EngineStateError(
        _variant=11
    )
    comptime payload_resource_budget_exceeded = EngineStateError(_variant=12)
    comptime encoded_buffer_allocation_failed = EngineStateError(_variant=13)
    comptime decoded_buffer_allocation_failed = EngineStateError(_variant=14)
    comptime hash_buffer_allocation_failed = EngineStateError(_variant=15)
    comptime invalid_tensor_record = EngineStateError(_variant=16)
    comptime invalid_tensor_pack_order = EngineStateError(_variant=17)
    comptime tensor_not_found = EngineStateError(_variant=18)
    comptime invalid_encode_request = EngineStateError(_variant=19)
    comptime parameter_fingerprint_mismatch = EngineStateError(_variant=20)
    comptime non_finite = EngineStateError(_variant=21)

    def identifier(self) -> String:
        # derived: seven-member groups bound private lookup complexity;
        # changing a cutpoint changes grouping, never the closed identifiers.
        if self._variant <= 7:
            return self._identifier_group_zero()
        if self._variant <= 14:
            return self._identifier_group_one()
        return self._identifier_group_two()

    def _identifier_group_zero(self) -> String:
        if self == Self.invalid_state_artifact:
            return "invalid_state_artifact"
        if self == Self.state_byte_count_mismatch:
            return "state_byte_count_mismatch"
        if self == Self.state_resource_overflow:
            return "state_resource_overflow"
        if self == Self.parameter_inventory_mismatch:
            return "parameter_inventory_mismatch"
        if self == Self.parameter_materialization:
            return "parameter_materialization"
        if self == Self.parameter_generation_mismatch:
            return "parameter_generation_mismatch"
        if self == Self.invalid_format:
            return "invalid_format"
        return "unknown_engine_state_error"

    def _identifier_group_one(self) -> String:
        if self == Self.invalid_expected_sha256:
            return "invalid_expected_sha256"
        if self == Self.complete_file_sha256_mismatch:
            return "complete_file_sha256_mismatch"
        if self == Self.file_resource_budget_exceeded:
            return "file_resource_budget_exceeded"
        if self == Self.tensor_count_resource_budget_exceeded:
            return "tensor_count_resource_budget_exceeded"
        if self == Self.payload_resource_budget_exceeded:
            return "payload_resource_budget_exceeded"
        if self == Self.encoded_buffer_allocation_failed:
            return "encoded_buffer_allocation_failed"
        if self == Self.decoded_buffer_allocation_failed:
            return "decoded_buffer_allocation_failed"
        return "unknown_engine_state_error"

    def _identifier_group_two(self) -> String:
        if self == Self.hash_buffer_allocation_failed:
            return "hash_buffer_allocation_failed"
        if self == Self.invalid_tensor_record:
            return "invalid_tensor_record"
        if self == Self.invalid_tensor_pack_order:
            return "invalid_tensor_pack_order"
        if self == Self.tensor_not_found:
            return "tensor_not_found"
        if self == Self.invalid_encode_request:
            return "invalid_encode_request"
        if self == Self.parameter_fingerprint_mismatch:
            return "parameter_fingerprint_mismatch"
        if self == Self.non_finite:
            return "non_finite"
        return "unknown_engine_state_error"
