using System;
using System.IO;
using System.Numerics;
using System.Text;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1;
using Kamerton.Optimized.Kernels;
using Kamerton.Optimized.Runner.Artifact;
using Kamerton.TensorPack;

namespace Kamerton.Optimized.Runner.Forward;

/// <summary>
/// Serializes the actual native storage with the existing codec and report-last publication transaction.
/// </summary>
internal static class OptimizedForwardOutputs
{
    internal static ArtifactReference Stage<TStorage>(
        ArtifactPublicationTransaction transaction,
        string name,
        FloatTensor<TStorage> tensor
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        ElementDType dtype = FloatTensor<TStorage>.DataType;
        byte[] payload = new byte[checked((int)tensor.Shape.ElementCount * ElementDTypeContract.GetByteCount(dtype))];
        if ((object)tensor is FloatTensor<float> binary32)
        {
            TensorPackRecordPayload.EncodeBinary32(binary32.Values, payload);
        }
        else if ((object)tensor is FloatTensor<BFloat16> bfloat16)
        {
            TensorPackRecordPayload.WriteBFloat16(bfloat16.Values, 0, payload);
        }
        else
        {
            throw new InvalidOperationException("The forward result has no admitted storage codec.");
        }

        TensorPackRecord record = new(name, dtype, tensor.Shape.Dimensions, payload);
        using RunnerTensorPackStage stage = new();
        TensorPackWriteResult written = TensorPackCodec.WriteTensorPack(
            stage,
            [record],
            Budget(name, tensor.Shape, (ulong)payload.Length)
        );
        using Stream source = stage.OpenStagedSource();
        ArtifactReference artifact = transaction.StageOutput(name, source, written.ByteCount);
        return artifact.Sha256 == written.Sha256
            ? artifact
            : throw new InvalidOperationException(
                "Published forward storage differs from its authenticated TensorPack."
            );
    }

    internal static TensorPackResourceBudget Budget(string name, TensorShape shape, ulong payloadBytes)
    {
        ulong fileBytes = checked(
            payloadBytes
            + TensorPackFormat.FileHeaderByteCount
            + TensorPackFormat.TensorRecordHeaderByteCount
            + (ulong)shape.Rank * sizeof(ulong)
            + (ulong)Encoding.UTF8.GetByteCount(name)
            + TensorPackFormat.PayloadAlignmentByteCount
            - 1
        );
        return new TensorPackResourceBudget(fileBytes, 1, payloadBytes);
    }
}
