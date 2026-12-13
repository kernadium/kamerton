"""Shared Python-family TENSORPACK-001 read facade."""

from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.tensorpack import (
    TensorDType,
    TensorPackFormatError,
    TensorPackResourceBudget,
    TensorPackStagedSink,
    TensorPackWriteReceipt,
    TensorRecord,
    TensorRecordSource,
)
from kamerton_canonical.tensorpack import hash_tensorpack_stream as hash_tensor_pack
from kamerton_canonical.tensorpack import read_tensorpack_stream as read_tensor_pack
from kamerton_canonical.tensorpack import write_tensorpack_stream as write_tensor_pack

__all__ = [
    "CanonicalReferenceError",
    "TensorDType",
    "TensorPackFormatError",
    "TensorPackResourceBudget",
    "TensorPackStagedSink",
    "TensorPackWriteReceipt",
    "TensorRecord",
    "TensorRecordSource",
    "hash_tensor_pack",
    "read_tensor_pack",
    "write_tensor_pack",
]
