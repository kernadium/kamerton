namespace Kamerton.TensorPack;

/// <summary>Authenticates bytes emitted to a caller-owned TensorPack destination.</summary>
internal sealed record TensorPackWriteResult(ulong ByteCount, string Sha256);
