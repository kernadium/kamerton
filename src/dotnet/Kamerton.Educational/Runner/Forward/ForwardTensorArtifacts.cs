using System;
using System.IO;
using System.Numerics;
using System.Text;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Runner.Artifact;
using Kamerton.TensorPack;

namespace Kamerton.Educational.Runner.Forward;

/// <summary>Publishes the exact retained output storage without conversion or another graph store.</summary>
internal static class ForwardTensorArtifacts
{
    internal static ArtifactReference Stage(ArtifactPublicationTransaction transaction, string name, TensorView tensor)
    {
        TensorPackRecord record = Capture(name, tensor);
        ulong maximumBytes = checked(
            (ulong)record.Payload.Length
            + TensorPackFormat.FileHeaderByteCount
            + TensorPackFormat.TensorRecordHeaderByteCount
            + (ulong)tensor.Shape.Rank * sizeof(ulong)
            + (ulong)Encoding.UTF8.GetByteCount(name)
            + TensorPackFormat.PayloadAlignmentByteCount
            - 1
        );
        using RunnerTensorPackStage stage = new();
        TensorPackWriteResult result = TensorPackCodec.WriteTensorPack(
            stage,
            [record],
            new TensorPackResourceBudget(maximumBytes, 1, (ulong)record.Payload.Length)
        );
        using Stream source = stage.OpenStagedSource();
        ArtifactReference artifact = transaction.StageOutput(name, source, result.ByteCount);
        return string.Equals(artifact.Sha256, result.Sha256, StringComparison.Ordinal)
            ? artifact
            : throw new InvalidOperationException("The staged forward output changed after TensorPack authentication.");
    }

    internal static TensorPackRecord Capture(string name, TensorView tensor)
    {
        int elementBytes = ElementDTypeContract.GetByteCount(tensor.ElementDType);
        byte[] payload = new byte[checked((int)tensor.Shape.ElementCount * elementBytes)];
        if (tensor.ElementDType == ElementDType.Binary32)
        {
            TensorPackRecordPayload.EncodeBinary32(tensor.GetReadOnlyStorage<float>(), payload);
        }
        else if (tensor.ElementDType == ElementDType.BFloat16)
        {
            TensorPackRecordPayload.WriteBFloat16(tensor.GetReadOnlyStorage<BFloat16>(), 0, payload);
        }
        else
        {
            throw new InvalidOperationException("Forward produced an unsupported output storage dtype.");
        }

        return new TensorPackRecord(name, tensor.ElementDType, tensor.Shape.Dimensions, payload);
    }
}
