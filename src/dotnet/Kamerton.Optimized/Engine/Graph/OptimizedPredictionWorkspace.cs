using System;
using System.Collections.Generic;
using System.Globalization;
using System.Numerics;
using System.Runtime.CompilerServices;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Optimized.Engine.Parameter;
using Kamerton.Optimized.Kernels;
using Kamerton.Optimized.Kernels.Simd;

namespace Kamerton.Optimized.Engine.Graph;

/// <summary>
/// Private prediction scratch: no tensor or binding from here may escape into an owning result/cache.
/// </summary>
internal sealed class OptimizedPredictionWorkspace<TStorage>
    where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
{
    private readonly Dictionary<FloatTensor<TStorage>, TensorViewBinding> bindings =
    [
        with(ReferenceEqualityComparer.Instance),
    ];

    internal OptimizedPredictionWorkspace(
        ModelConfiguration model,
        WorkloadConfiguration workload,
        IReadOnlyDictionary<string, TensorViewBinding> parameters,
        MaterializationLimit? limit,
        int elementwiseMaximumDegree = 0
    )
    {
        BatchSize = workload.BatchSize;
        int storageWidth = Unsafe.SizeOf<TStorage>();
        ulong knownBytes = checked(
            KnownScratchBytes(model, BatchSize, storageWidth)
            + ParameterMaterializationBudget.KnownPredictionBytes(
                model,
                typeof(TStorage) == typeof(float) ? 0 : storageWidth
            )
        );
        ParameterMaterializationBudget.RequireKnownBytes(knownBytes, limit, "Prepared prediction");
        SimdGemmWorkspace? gemmWorkspace =
            BatchSize >= SimdGemmTileSizes.BlockedBatchThreshold ? new SimdGemmWorkspace() : null;
        Dictionary<(bool ByFeatures, int Owners), PreparedProjectionRows<TStorage>> projectionRows = [];
        PreparedProjectionRows<TStorage> modelRows = GetOrCreateProjectionRows(
            projectionRows,
            BatchSize,
            model.ModelWidth,
            gemmWorkspace
        );
        PreparedProjectionRows<TStorage> intermediateRows = GetOrCreateProjectionRows(
            projectionRows,
            BatchSize,
            model.IntermediateWidth,
            gemmWorkspace
        );
        PreparedProjectionRows<TStorage> outputRows = GetOrCreateProjectionRows(
            projectionRows,
            BatchSize,
            model.OutputWidth,
            gemmWorkspace
        );
        PreparedElementwiseRows<TStorage> modelElementwise = new(BatchSize, model.ModelWidth, elementwiseMaximumDegree);
        PreparedElementwiseRows<TStorage> intermediateElementwise =
            model.IntermediateWidth == model.ModelWidth
                ? modelElementwise
                : new(BatchSize, model.IntermediateWidth, elementwiseMaximumDegree);
        InputProjection = new(BatchSize, model.ModelWidth, modelRows);
        InputWeight = parameters["input_projection.weight"];
        Blocks = new PredictionBlockStorage<TStorage>[model.BlockCount];
        for (int block = 0; block < Blocks.Length; block++)
        {
            string prefix = "blocks." + block.ToString("D8", CultureInfo.InvariantCulture) + ".";
            Blocks[block] = new(
                model,
                BatchSize,
                prefix,
                parameters,
                modelRows,
                intermediateRows,
                modelElementwise,
                intermediateElementwise
            );
        }
        FinalNormalization = new(BatchSize, model.ModelWidth, elementwiseRows: modelElementwise);
        FinalStatistics = new(BatchSize);
        FinalScale = parameters["final_normalization.normalization_scale"];
        Output = new(BatchSize, model.OutputWidth, outputRows);
        OutputWeight = parameters["output_projection.weight"];
        OutputBias = model.OutputBias ? parameters["output_projection.bias"] : null;
        Register(InputProjection);
        Register(FinalNormalization);
        Register(Output);
        foreach (PredictionBlockStorage<TStorage> block in Blocks)
        {
            Register(block.Normalized);
            Register(block.Up);
            Register(block.Gate);
            Register(block.Gated);
            Register(block.Down);
            Register(block.Residual);
        }
    }

    internal int BatchSize { get; }
    internal PredictionTensorStorage<TStorage> InputProjection { get; }
    internal TensorViewBinding InputWeight { get; }
    internal PredictionBlockStorage<TStorage>[] Blocks { get; }
    internal PredictionTensorStorage<TStorage> FinalNormalization { get; }
    internal PredictionRmsStatistics FinalStatistics { get; }
    internal TensorViewBinding FinalScale { get; }
    internal PredictionTensorStorage<TStorage> Output { get; }
    internal TensorViewBinding OutputWeight { get; }
    internal TensorViewBinding? OutputBias { get; }

    internal TensorViewBinding Binding(FloatTensor<TStorage> tensor) => bindings[tensor];

    private void Register(PredictionTensorStorage<TStorage> storage) => bindings.Add(storage.Tensor, storage.Binding);

    internal static ulong KnownScratchBytes(ModelConfiguration model, int batchSize, int storageWidth)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(batchSize, 1);
        ulong batch = checked((ulong)batchSize);
        ulong blocks = checked((ulong)model.BlockCount);
        ulong width = checked((ulong)model.ModelWidth);
        ulong intermediate = checked((ulong)model.IntermediateWidth);
        ulong stored = checked(
            batch
            * (2 * width + (ulong)model.OutputWidth + blocks * (3 * width + 3 * intermediate))
            * (ulong)storageWidth
        );
        ulong statistics = checked(2 * batch * (blocks + 1) * sizeof(float));
        ulong gemmWorkspace =
            batchSize >= SimdGemmTileSizes.BlockedBatchThreshold
                ? SimdGemmWorkspace.KnownRetainedBytes(
                    ParallelRowExecution.EffectiveDegree(batchSize, maximumDegree: 0)
                )
                : 0UL;
        // Known array payloads only; this is not total managed-heap/RSS accounting.
        return checked(stored + statistics + gemmWorkspace);
    }

    private static PreparedProjectionRows<TStorage> GetOrCreateProjectionRows(
        Dictionary<(bool ByFeatures, int Owners), PreparedProjectionRows<TStorage>> cache,
        int batchSize,
        int outputWidth,
        SimdGemmWorkspace? gemmWorkspace
    )
    {
        // Sequential projections within one workspace reuse one scheduler per partition shape so thread-pool
        // ticket pressure stays O(workers) instead of growing with block count.
        if (batchSize >= SimdGemmTileSizes.BlockedBatchThreshold)
        {
            (bool ByFeatures, int Owners) blockedKey = (false, batchSize);
            if (!cache.TryGetValue(blockedKey, out PreparedProjectionRows<TStorage>? blockedRows))
            {
                blockedRows = new PreparedProjectionRows<TStorage>(
                    batchSize,
                    outputWidth: outputWidth,
                    gemmWorkspace: gemmWorkspace
                );
                cache.Add(blockedKey, blockedRows);
            }

            return blockedRows;
        }

        bool byFeatures = SimdProjectionExecution.ShouldPartitionByFeatures(
            batchSize,
            outputWidth,
            maximumDegree: 0,
            out int owners
        );
        (bool ByFeatures, int Owners) key = (byFeatures, byFeatures ? owners : batchSize);
        if (!cache.TryGetValue(key, out PreparedProjectionRows<TStorage>? rows))
        {
            rows = new PreparedProjectionRows<TStorage>(batchSize, outputWidth: outputWidth);
            cache.Add(key, rows);
        }

        return rows;
    }
}

/// <summary>One nonescaping typed destination and stable read binding.</summary>
internal sealed class PredictionTensorStorage<TStorage>
    where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
{
    internal PredictionTensorStorage(
        int batchSize,
        int width,
        PreparedProjectionRows<TStorage>? rows = null,
        PreparedElementwiseRows<TStorage>? elementwiseRows = null
    )
    {
        TensorShape shape = new([(ulong)batchSize, (ulong)width]);
        TStorage[] values = FloatTensor<TStorage>.Allocate(shape, "Prediction workspace");
        Values = values;
        Tensor = FloatTensor<TStorage>.BorrowOwnedStorage(
            values,
            shape,
            StorageIdentity.ForOwner(values),
            "Prediction workspace"
        );
        Binding = TensorViewBinding.Create(Tensor);
        Rows = rows;
        ElementwiseRows = elementwiseRows;
    }

    internal Memory<TStorage> Values { get; }
    internal FloatTensor<TStorage> Tensor { get; }
    internal TensorViewBinding Binding { get; }
    internal PreparedProjectionRows<TStorage>? Rows { get; }
    internal PreparedElementwiseRows<TStorage>? ElementwiseRows { get; }
}

/// <summary>The original FP32 statistics remain computed on every normalization.</summary>
internal sealed class PredictionRmsStatistics
{
    private readonly float[] meanSquare;
    private readonly float[] inverse;

    internal PredictionRmsStatistics(int batchSize)
    {
        TensorShape shape = new([(ulong)batchSize]);
        meanSquare = FloatTensor<float>.Allocate(shape, "RMSNorm mean-square cache");
        inverse = FloatTensor<float>.Allocate(shape, "RMSNorm inverse-root cache");
    }

    internal RmsNormForwardDestination<TStorage> Destination<TStorage>(Memory<TStorage> normalized)
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage> => new(normalized, meanSquare, inverse);
}

/// <summary>Named per-block destinations and immutable generation-owned parameter bindings.</summary>
internal sealed class PredictionBlockStorage<TStorage>
    where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
{
    internal PredictionBlockStorage(
        ModelConfiguration model,
        int batchSize,
        string prefix,
        IReadOnlyDictionary<string, TensorViewBinding> parameters,
        PreparedProjectionRows<TStorage> modelRows,
        PreparedProjectionRows<TStorage> intermediateRows,
        PreparedElementwiseRows<TStorage> modelElementwise,
        PreparedElementwiseRows<TStorage> intermediateElementwise
    )
    {
        Normalized = new(batchSize, model.ModelWidth, elementwiseRows: modelElementwise);
        Statistics = new(batchSize);
        Up = new(batchSize, model.IntermediateWidth, intermediateRows);
        Gate = new(batchSize, model.IntermediateWidth, intermediateRows);
        Gated = new(batchSize, model.IntermediateWidth, elementwiseRows: intermediateElementwise);
        Down = new(batchSize, model.ModelWidth, modelRows);
        Residual = new(batchSize, model.ModelWidth, elementwiseRows: modelElementwise);
        Scale = parameters[prefix + "normalization_scale"];
        UpWeight = parameters[prefix + "up_projection.weight"];
        GateWeight = parameters[prefix + "gate_projection.weight"];
        DownWeight = parameters[prefix + "down_projection.weight"];
    }

    internal PredictionTensorStorage<TStorage> Normalized { get; }
    internal PredictionRmsStatistics Statistics { get; }
    internal PredictionTensorStorage<TStorage> Up { get; }
    internal PredictionTensorStorage<TStorage> Gate { get; }
    internal PredictionTensorStorage<TStorage> Gated { get; }
    internal PredictionTensorStorage<TStorage> Down { get; }
    internal PredictionTensorStorage<TStorage> Residual { get; }
    internal TensorViewBinding Scale { get; }
    internal TensorViewBinding UpWeight { get; }
    internal TensorViewBinding GateWeight { get; }
    internal TensorViewBinding DownWeight { get; }
}
