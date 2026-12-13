"""Stable typed refusals for public TensorPack boundaries."""


@fieldwise_init
struct TensorPackError(Equatable, ImplicitlyCopyable):
    """One closed machine-readable TensorPack refusal."""

    var _variant: UInt8

    comptime invalid_format = TensorPackError(_variant=1)
    comptime invalid_expected_sha256 = TensorPackError(_variant=2)
    comptime complete_file_sha256_mismatch = TensorPackError(_variant=3)
    comptime file_resource_budget_exceeded = TensorPackError(_variant=4)
    comptime tensor_count_resource_budget_exceeded = TensorPackError(_variant=5)
    comptime payload_resource_budget_exceeded = TensorPackError(_variant=6)
    comptime encoded_buffer_allocation_failed = TensorPackError(_variant=7)
    comptime decoded_buffer_allocation_failed = TensorPackError(_variant=8)
    comptime hash_buffer_allocation_failed = TensorPackError(_variant=9)
    comptime invalid_tensor_record = TensorPackError(_variant=10)
    comptime invalid_tensor_pack_order = TensorPackError(_variant=11)
    comptime tensor_not_found = TensorPackError(_variant=12)
    comptime invalid_encode_request = TensorPackError(_variant=13)

    def identifier(self) -> String:
        # derived: seven-member groups bound private lookup complexity;
        # changing a cutpoint changes grouping, never the closed identifiers.
        if self._variant <= 7:
            return self._identifier_group_zero()
        return self._identifier_group_one()

    def _identifier_group_zero(self) -> String:
        """Return the stable cross-language refusal identity."""
        if self == Self.invalid_format:
            return "invalid_format"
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
        return "unknown_tensorpack_error"

    def _identifier_group_one(self) -> String:
        """Return the stable cross-language refusal identity."""
        if self == Self.decoded_buffer_allocation_failed:
            return "decoded_buffer_allocation_failed"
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
        return "unknown_tensorpack_error"
