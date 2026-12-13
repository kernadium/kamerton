using System;
using System.Collections.Generic;
using System.Collections.ObjectModel;
using System.Globalization;
using System.Linq;
using System.Text;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Engine.Parameter;
using Kamerton.TensorPack;

namespace Kamerton.Optimized.Engine.Cache;

/// <summary>Producer-private dotnet_optimized cache inventory; this is not an ordinary protocol activation.</summary>
internal sealed class OptimizedCacheLayout
{
    private readonly Dictionary<string, (ElementDType DType, TensorShape Shape)> records =
    [
        with(StringComparer.Ordinal),
    ];
    private readonly Dictionary<string, ReadOnlyMemory<byte>> metadata = [with(StringComparer.Ordinal)];

    internal OptimizedCacheLayout(
        ConfigurationRecord configuration,
        OptimizedParameterRegistry parameters,
        string batchIdentity,
        ElementDType storage
    )
    {
        WorkloadConfiguration workload = configuration.WorkloadConfiguration
            ?? throw new ArgumentException("Native cache persistence requires a complete workload.");
        ModelConfiguration model = configuration.ModelConfiguration;
        AddMetadata("snapshot_type", "dotnet_optimized.native_activation_cache.v1");
        AddMetadata(
            "configuration_sha256",
            ConfigurationCodec.ComputeSha256(ConfigurationCodec.Serialize(configuration))
        );
        AddMetadata("parameter_fingerprint_sha256", parameters.Fingerprint.Value);
        AddMetadata("parameter_generation_id", parameters.ParameterGenerationId.Value);
        AddMetadata("batch_identity", BatchIdentity.Parse(batchIdentity).Value);
        TensorShape modelShape = new([(ulong)workload.BatchSize, (ulong)model.ModelWidth]);
        TensorShape intermediate = new([(ulong)workload.BatchSize, (ulong)model.IntermediateWidth]);
        TensorShape normalizationScale = new([(ulong)model.ModelWidth]);
        TensorShape statisticShape = new([(ulong)workload.BatchSize]);
        Add("input", storage, new([(ulong)workload.BatchSize, (ulong)model.InputWidth]));
        Add("output", storage, new([(ulong)workload.BatchSize, (ulong)model.OutputWidth]));
        for (int index = 0; index < model.BlockCount; index++)
        {
            string prefix = BlockPrefix(index);
            AddNormalization(prefix, storage, modelShape, normalizationScale, statisticShape);
            Add(prefix + ".normalized_residual_stream", storage, modelShape);
            Add(prefix + ".up_projection", storage, intermediate);
            Add(prefix + ".gate_projection", storage, intermediate);
            Add(prefix + ".gated_activation", storage, intermediate);
        }

        AddNormalization("final_normalization", storage, modelShape, normalizationScale, statisticShape);
        Add("final_normalization.normalized_residual_stream", storage, modelShape);
        if (model.OutputBias)
        {
            Add("output_projection.weight", storage, new([(ulong)model.OutputWidth, (ulong)model.ModelWidth]));
        }

        Records = new ReadOnlyDictionary<string, (ElementDType DType, TensorShape Shape)>(records);
        Metadata = new ReadOnlyDictionary<string, ReadOnlyMemory<byte>>(metadata);
    }

    internal IReadOnlyDictionary<string, (ElementDType DType, TensorShape Shape)> Records { get; }
    internal IReadOnlyDictionary<string, ReadOnlyMemory<byte>> Metadata { get; }

    internal TensorPackResourceBudget Budget()
    {
        ulong bytes = TensorPackFormat.FileHeaderByteCount;
        ulong payload = 0;
        foreach ((string name, (ElementDType dtype, TensorShape shape)) in Records)
        {
            ulong extent = checked(shape.ElementCount * (ulong)ElementDTypeContract.GetByteCount(dtype));
            payload = checked(payload + extent);
            bytes = checked(
                bytes
                + extent
                + TensorPackFormat.TensorRecordHeaderByteCount
                + (ulong)shape.Rank * sizeof(ulong)
                + (ulong)Encoding.UTF8.GetByteCount(name)
                + TensorPackFormat.PayloadAlignmentByteCount
                - 1
            );
        }

        return new TensorPackResourceBudget(bytes, checked((uint)Records.Count), payload);
    }

    internal IEnumerable<ITensorPackRecordSource> MetadataSources()
    {
        return Metadata.Select(pair =>
            (ITensorPackRecordSource)
                new TensorPackRecord(pair.Key, ElementDType.Unsigned8, [(ulong)pair.Value.Length], pair.Value.Span)
        );
    }

    internal static string BlockPrefix(int index)
    {
        return "blocks." + index.ToString("D8", CultureInfo.InvariantCulture);
    }

    private void AddMetadata(string name, string value)
    {
        byte[] bytes = Encoding.ASCII.GetBytes(value);
        metadata.Add("metadata." + name, bytes);
        Add("metadata." + name, ElementDType.Unsigned8, new([(ulong)bytes.Length]));
    }

    private void AddNormalization(
        string prefix,
        ElementDType storage,
        TensorShape model,
        TensorShape normalizationScale,
        TensorShape statisticShape
    )
    {
        Add(prefix + ".residual_stream", storage, model);
        Add(prefix + ".normalization_scale", storage, normalizationScale);
        Add(prefix + ".mean_square", ElementDType.Binary32, statisticShape);
        Add(prefix + ".inverse_root_mean_square", ElementDType.Binary32, statisticShape);
    }

    private void Add(string name, ElementDType dtype, TensorShape shape)
    {
        records.Add(name, (dtype, shape));
    }
}
