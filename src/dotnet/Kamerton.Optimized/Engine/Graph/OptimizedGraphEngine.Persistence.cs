using System;
using System.Collections.Generic;
using System.IO;
using System.Numerics;
using System.Runtime.InteropServices;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Optimized.Engine.Cache;
using Kamerton.Optimized.Kernels;
using Kamerton.Optimized.Kernels.Kernel;
using Kamerton.Optimized.Kernels.KernelSet;
using Kamerton.TensorPack;

namespace Kamerton.Optimized.Engine.Graph;

/// <content>
/// Persists native dotnet_optimized caches without activating ordinary snapshot roles or replaying forward.
/// </content>
internal sealed partial class OptimizedGraphEngine<TStorage>
    where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
{
    internal IReadOnlyList<ITensorPackRecordSource> ExportActivationCache(
        WorkloadConfiguration workload,
        OptimizedActivationCache<TStorage> cache,
        string batchIdentity
    )
    {
        lock (operationLock)
        {
            RequirePersistenceWorkload(workload);
            RequireCurrentCache(workload, cache, BatchIdentity.Parse(batchIdentity));
            OptimizedCacheLayout layout = CacheLayout(batchIdentity);
            List<ITensorPackRecordSource> records = [.. layout.MetadataSources()];
            AddTensor(records, "input", cache.Input);
            AddTensor(records, "output", cache.Output);
            foreach (OptimizedBlockActivation<TStorage> block in cache.Blocks)
            {
                string prefix = OptimizedCacheLayout.BlockPrefix(block.BlockNumber);
                ExportNormalization(records, prefix, block.Normalization);
                AddTensor(records, prefix + ".normalized_residual_stream", block.Normalized);
                AddTensor(records, prefix + ".up_projection", block.UpProjection);
                AddTensor(records, prefix + ".gate_projection", block.SwiGlu.GateProjection);
                AddTensor(records, prefix + ".gated_activation", block.GatedActivation);
            }

            ExportNormalization(records, "final_normalization", cache.FinalActivation.Normalization);
            AddTensor(records, "final_normalization.normalized_residual_stream", cache.FinalActivation.Normalized);
            if (cache.FinalActivation.DenseOutput is not null)
            {
                AddTensor(records, "output_projection.weight", cache.FinalActivation.DenseOutput.Weight);
            }

            return records.AsReadOnly();
        }
    }

    /// <summary>
    /// Authenticates private bytes and publishes fresh local authority only after complete restoration.
    /// </summary>
    /// <remarks>
    /// Producer/build provenance is joined by the ordinary adapter; this native API supplies no such authority.
    /// </remarks>
    internal OptimizedActivationCache<TStorage> RestoreActivationCache(
        WorkloadConfiguration workload,
        Stream source,
        ulong byteCount,
        string sha256,
        string batchIdentity
    )
    {
        // This owner has immutable configuration/parameters. Authenticate private external bytes without
        // holding the operation lock; only fresh kernel authority and live-cache publication are serialized.
        RequirePersistenceWorkload(workload);
        OptimizedCacheLayout layout = CacheLayout(batchIdentity);
        OptimizedCacheRecordSink sink = new(layout);
        TensorPackCodec.ReadTensorPack(source, byteCount, sha256, layout.Budget(), sink);
        ValidateCacheTensors(layout, sink);
        lock (operationLock)
        {
            KernelExecutionScope scope = new(BatchIdentity.Parse(batchIdentity), Parameters.ParameterGenerationId);
            OptimizedBlockActivation<TStorage>[] blocks = new OptimizedBlockActivation<TStorage>[
                configuration.ModelConfiguration.BlockCount
            ];
            for (int index = 0; index < blocks.Length; index++)
            {
                string prefix = OptimizedCacheLayout.BlockPrefix(index);
                FloatTensor<TStorage> upProjection = sink.Tensor<TStorage>(prefix + ".up_projection");
                blocks[index] = new OptimizedBlockActivation<TStorage>(
                    index,
                    RestoreNormalization(sink, prefix, scope),
                    sink.Tensor<TStorage>(prefix + ".normalized_residual_stream"),
                    upProjection,
                    kernels.RestoreSwiGlu(scope, upProjection, sink.Tensor<TStorage>(prefix + ".gate_projection")),
                    sink.Tensor<TStorage>(prefix + ".gated_activation")
                );
            }

            FloatTensor<TStorage> finalNormalized = sink.Tensor<TStorage>(
                "final_normalization.normalized_residual_stream"
            );
            DenseForwardCache<TStorage>? dense = configuration.ModelConfiguration.OutputBias
                ? kernels.RestoreDense(scope, finalNormalized, sink.Tensor<TStorage>("output_projection.weight"))
                : null;
            OptimizedFinalActivation<TStorage> final = new(
                RestoreNormalization(sink, "final_normalization", scope),
                finalNormalized,
                dense
            );
            OptimizedActivationCache<TStorage> restored = new(
                engineOwnerIdentity,
                configuration,
                workload,
                scope,
                sink.Tensor<TStorage>("input"),
                sink.Tensor<TStorage>("output"),
                blocks,
                final
            );
            mostRecentActivationCache = restored;
            return restored;
        }
    }

    private RmsNormForwardCache<TStorage> RestoreNormalization(
        OptimizedCacheRecordSink sink,
        string prefix,
        KernelExecutionScope scope
    )
    {
        return kernels.RestoreNormalization(
            scope,
            sink.Tensor<TStorage>(prefix + ".residual_stream"),
            sink.Tensor<TStorage>(prefix + ".normalization_scale"),
            sink.Tensor<float>(prefix + ".mean_square"),
            sink.Tensor<float>(prefix + ".inverse_root_mean_square")
        );
    }

    private void ValidateCacheTensors(OptimizedCacheLayout layout, OptimizedCacheRecordSink sink)
    {
        sink.ValidateTensors();
        foreach (string name in computeParameters.Keys)
        {
            if (layout.Records.ContainsKey(name))
            {
                FloatTensor<TStorage> saved = sink.Tensor<TStorage>(name);
                FloatTensor<TStorage> expected = computeParameters[name].BindDirect<TStorage>(name);
                if (!MemoryMarshal.AsBytes(saved.Values).SequenceEqual(MemoryMarshal.AsBytes(expected.Values)))
                {
                    throw new ArgumentException($"Native cache retained parameter differs: {name}.");
                }
            }
        }
    }

    private OptimizedCacheLayout CacheLayout(string batchIdentity)
    {
        return new OptimizedCacheLayout(configuration, Parameters, batchIdentity, FloatTensor<TStorage>.DataType);
    }

    private void RequirePersistenceWorkload(WorkloadConfiguration workload)
    {
        if (configuration.WorkloadConfiguration != workload)
        {
            throw new ArgumentException("Native cache persistence requires the complete configured workload.");
        }
    }

    private static void ExportNormalization(
        List<ITensorPackRecordSource> records,
        string prefix,
        RmsNormForwardCache<TStorage> cache
    )
    {
        AddTensor(records, prefix + ".residual_stream", cache.ResidualStream);
        AddTensor(records, prefix + ".normalization_scale", cache.NormalizationScale);
        AddTensor(records, prefix + ".mean_square", cache.MeanSquare);
        AddTensor(records, prefix + ".inverse_root_mean_square", cache.InverseRootMeanSquare);
    }

    private static void AddTensor<TValue>(
        List<ITensorPackRecordSource> records,
        string name,
        FloatTensor<TValue> tensor
    )
        where TValue : unmanaged, IFloatingPointIeee754<TValue>
    {
        records.Add(new FloatingTensorRecordSource<TValue>(name, tensor));
    }
}
