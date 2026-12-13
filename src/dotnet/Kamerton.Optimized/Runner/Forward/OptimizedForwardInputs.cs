using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Numerics;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Engine.Parameter;
using Kamerton.Optimized.Engine.State;
using Kamerton.Optimized.Kernels;
using Kamerton.TensorPack;
using FloatTensor = Kamerton.Optimized.Kernels.FloatTensor<float>;

namespace Kamerton.Optimized.Runner.Forward;

/// <summary>
/// Authenticates source packs before native admission and the existing optimized first-store conversion.
/// </summary>
internal static class OptimizedForwardInputs
{
    internal static OptimizedParameterRegistry Parameters(
        string requestPath,
        ArtifactReference artifact,
        ConfigurationRecord configuration
    )
    {
        using Stream source = Open(requestPath, artifact);
        return Parameters(source, ByteCount(artifact), artifact.Sha256, configuration);
    }

    internal static OptimizedParameterRegistry Parameters(
        Stream source,
        ulong byteCount,
        string sha256,
        ConfigurationRecord configuration
    )
    {
        ParameterShapePlan plan = ParameterShapePlan.Create(configuration.ModelConfiguration);
        EngineStateStagedRecordSink sink = new(configuration, plan);
        try
        {
            TensorPackCodec.ReadTensorPack(
                source,
                byteCount,
                sha256,
                EngineStateResourceBudget.For(plan),
                new OptimizedForwardParameterSink(sink)
            );
            OptimizedParameterRegistry parameters = sink.CreateCandidate();
            sink.ReleaseCandidate();
            return parameters;
        }
        catch
        {
            sink.Abort();
            throw;
        }
    }

    internal static TensorViewBinding Batch<TStorage>(
        string requestPath,
        ArtifactReference artifact,
        ConfigurationRecord configuration,
        string? logicalRole = null
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        using Stream source = Open(requestPath, artifact);
        return Batch<TStorage>(
            source,
            ByteCount(artifact),
            artifact.Sha256,
            logicalRole ?? artifact.Name,
            configuration
        );
    }

    internal static TensorViewBinding Batch<TStorage>(
        Stream source,
        ulong byteCount,
        string sha256,
        string role,
        ConfigurationRecord configuration
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        WorkloadConfiguration workload = configuration.WorkloadConfiguration!;
        bool input = role == "input";
        bool classes = !input && workload.LossIdentity == LossIdentity.SoftmaxCrossEntropy;
        ModelConfiguration model = configuration.ModelConfiguration;
        TensorShape shape = classes
            ? new([(ulong)workload.BatchSize])
            : new([(ulong)workload.BatchSize, (ulong)(input ? model.InputWidth : model.OutputWidth)]);
        byte[] payload = new byte[checked((int)shape.ElementCount * sizeof(float))];
        TensorPackRecordDescriptor record = ReadBatchRecord(source, byteCount, sha256, role, shape, payload);
        if (
            record.DType != (classes ? ElementDType.Unsigned32 : ElementDType.Binary32)
            || !shape.Dimensions.SequenceEqual(record.Dimensions)
        )
        {
            throw new ArgumentException(
                "forward source dtype and shape must match the configured input or loss target."
            );
        }

        if (classes)
        {
            uint[] values = new uint[checked((int)shape.ElementCount)];
            for (int index = 0; index < values.Length; index++)
            {
                values[index] = BinaryPrimitives.ReadUInt32LittleEndian(
                    payload.AsSpan(index * sizeof(uint), sizeof(uint))
                );
                if (values[index] >= (uint)model.OutputWidth)
                {
                    throw new ArgumentException("The target class index exceeds the configured output width.");
                }
            }

            OwnedTensorStorage<uint> storage = new(values);
            return TensorViewBinding.Create(
                storage,
                TensorViewDescriptor.CreateContiguous(shape, storage.Extent, storage.Identity, ElementDType.Unsigned32)
            );
        }

        float[] floating = new float[checked((int)shape.ElementCount)];
        TensorPackRecordPayload.DecodeBinary32(payload, floating);
        FloatTensor primary = FloatTensor.TakeOwnership(floating, shape, role);
        return TensorViewBinding.Create(DTypeKernel.FromPrimary<TStorage>(primary));
    }

    private static TensorPackRecordDescriptor ReadBatchRecord(
        Stream source,
        ulong byteCount,
        string sha256,
        string role,
        TensorShape shape,
        byte[] payload
    )
    {
        try
        {
            return TensorPackCodec.ReadTensorPackRecord(
                source,
                byteCount,
                role,
                sha256,
                OptimizedForwardOutputs.Budget(role, shape, (ulong)payload.Length),
                payload
            );
        }
        catch (KeyNotFoundException error)
        {
            // The existing reader raises this only after CRC and complete file authentication.
            throw new ArgumentException("The authenticated batch lacks its configured logical tensor name.", error);
        }
    }

    private static FileStream Open(string requestPath, ArtifactReference artifact)
    {
        string directory = Path.GetDirectoryName(Path.GetFullPath(requestPath))!;
        return File.OpenRead(Path.GetFullPath(artifact.Path, directory));
    }

    private static ulong ByteCount(ArtifactReference artifact)
    {
        return ulong.Parse(artifact.ByteCount, CultureInfo.InvariantCulture);
    }
}
