"""TensorPack-specific fail-closed errors."""

from enum import StrEnum

from kamerton_canonical.tensorpack import TensorPackFormatError as CanonicalTensorPackFormatError


class TensorPackErrorCode(StrEnum):
    """Stable reasons for rejecting TensorPack values, streams, and wire bytes."""

    INVALID_FORMAT = "invalid_format"
    INVALID_EXPECTED_SHA256 = "invalid_expected_sha256"
    COMPLETE_FILE_SHA256_MISMATCH = "complete_file_sha256_mismatch"
    FILE_RESOURCE_BUDGET_EXCEEDED = "file_resource_budget_exceeded"
    TENSOR_COUNT_RESOURCE_BUDGET_EXCEEDED = "tensor_count_resource_budget_exceeded"
    PAYLOAD_RESOURCE_BUDGET_EXCEEDED = "payload_resource_budget_exceeded"
    TENSOR_COUNT_OVERFLOW = "tensor_count_overflow"
    ENCODED_BYTE_COUNT_OVERFLOW = "encoded_byte_count_overflow"
    ENCODED_BUFFER_ALLOCATION_FAILED = "encoded_buffer_allocation_failed"
    DECODED_BUFFER_ALLOCATION_FAILED = "decoded_buffer_allocation_failed"
    HASH_BUFFER_ALLOCATION_FAILED = "hash_buffer_allocation_failed"
    STREAM_IO_FAILED = "stream_io_failed"
    DESTINATION_ALREADY_EXISTS = "destination_already_exists"
    DUPLICATE_TENSOR_NAME = "duplicate_tensor_name"
    REQUESTED_TENSOR_MISSING = "requested_tensor_missing"


class TensorPackFormatError(CanonicalTensorPackFormatError):
    """An authenticated byte sequence or typed value violates TensorPack v1."""

    def __init__(
        self,
        message: str,
        code: TensorPackErrorCode = TensorPackErrorCode.INVALID_FORMAT,
    ) -> None:
        super().__init__(message)
        self.code = code
