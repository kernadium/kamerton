namespace Kamerton.TensorPack;

internal sealed record TensorPackResourceBudget(
    ulong MaximumFileByteCount,
    uint MaximumTensorCount,
    ulong MaximumTotalPayloadByteCount
);
