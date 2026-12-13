using System;
using System.Collections.Generic;
using System.Collections.ObjectModel;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1;
using Kamerton.Optimized.Kernels.Simd;

namespace Kamerton.Optimized.Kernels.Kernel;

/// <summary>Owner-scoped witness advanced only by completed native projection arithmetic.</summary>
internal sealed class ProjectionExecutionWitness
{
    internal ulong Completed { get; private set; }

    internal void RecordCompletion()
    {
        Completed = checked(Completed + 1);
    }
}

/// <summary>Batch and parameter-generation identity bound to forward caches.</summary>
internal sealed record KernelExecutionScope
{
    internal KernelExecutionScope(BatchIdentity batchIdentity, ParameterGenerationId parameterGenerationId)
    {
        BatchIdentity = batchIdentity ?? throw new ArgumentNullException(nameof(batchIdentity));
        ParameterGenerationId = parameterGenerationId ?? throw new ArgumentNullException(nameof(parameterGenerationId));
    }

    internal BatchIdentity BatchIdentity { get; }

    internal ParameterGenerationId ParameterGenerationId { get; }
}

/// <summary>Resolved numerical mechanism included in every dotnet_optimized operation receipt.</summary>
internal sealed record KernelExecutionRoute
{
    private KernelExecutionRoute(
        string configurationIdentity,
        int laneCount,
        string resolvedRouteIdentity,
        string elementwiseRouteIdentity,
        string mseReductionRouteIdentity,
        string horizontalReductionRouteIdentity,
        string matrixMultiplicationRouteIdentity,
        string graphProjectionRouteIdentity,
        string batchReductionRouteIdentity,
        string softmaxRouteIdentity,
        string softmaxRowReductionRouteIdentity,
        string softmaxLossReductionRouteIdentity
    )
    {
        ConfigurationIdentity = configurationIdentity;
        LaneCount = laneCount;
        ResolvedRouteIdentity = resolvedRouteIdentity;
        ElementwiseRouteIdentity = elementwiseRouteIdentity;
        MseReductionRouteIdentity = mseReductionRouteIdentity;
        HorizontalReductionRouteIdentity = horizontalReductionRouteIdentity;
        MatrixMultiplicationRouteIdentity = matrixMultiplicationRouteIdentity;
        GraphProjectionRouteIdentity = graphProjectionRouteIdentity;
        BatchReductionRouteIdentity = batchReductionRouteIdentity;
        SoftmaxRouteIdentity = softmaxRouteIdentity;
        SoftmaxRowReductionRouteIdentity = softmaxRowReductionRouteIdentity;
        SoftmaxLossReductionRouteIdentity = softmaxLossReductionRouteIdentity;
    }

    internal string ConfigurationIdentity { get; }

    internal int LaneCount { get; }

    internal string ResolvedRouteIdentity { get; }

    internal string ElementwiseRouteIdentity { get; }

    internal string MseReductionRouteIdentity { get; }

    internal string HorizontalReductionRouteIdentity { get; }

    internal string MatrixMultiplicationRouteIdentity { get; }

    internal string GraphProjectionRouteIdentity { get; }

    internal string BatchReductionRouteIdentity { get; }

    internal string SoftmaxRouteIdentity { get; }

    internal string SoftmaxRowReductionRouteIdentity { get; }

    internal string SoftmaxLossReductionRouteIdentity { get; }

    internal static KernelExecutionRoute Capture(
        ExecutionConfiguration executionConfiguration,
        ElementDType storageDataType = ElementDType.Binary32
    )
    {
        ArgumentNullException.ThrowIfNull(executionConfiguration);
        string storage = storageDataType switch
        {
            ElementDType.Binary32 => "fp32",
            ElementDType.BFloat16 => "bf16",
            _ => throw new KernelException(
                KernelException.UnsupportedViewOrDType,
                "The optimized graph supports only fp32 and bf16 activation storage."
            ),
        };
        if (
            executionConfiguration.ComputeDtype != storage
            || executionConfiguration.StorageDtype != storage
            || executionConfiguration.AccumulationDtype != "fp32"
            || executionConfiguration.MasterDtype != "fp32"
        )
        {
            throw new KernelException(
                KernelException.UnsupportedViewOrDType,
                "The graph's typed storage must match its declared compute/storage route and fp32 accumulation/masters."
            );
        }

        SimdExecution.RequireAvailable();
        int laneCount = SimdExecution.LaneCount;
        string mechanism = SimdFloatVector.UseWide ? "system_runtime_intrinsics_vector512" : "system_numerics_vector";
        string storageSuffix = storageDataType == ElementDType.Binary32 ? string.Empty : ":bf16_stores";
        return new KernelExecutionRoute(
            executionConfiguration.ConfigurationId,
            laneCount,
            $"{executionConfiguration.ConfigurationId}:{mechanism}_fp32_{laneCount}{storageSuffix}",
            $"{mechanism}_fp32_{laneCount}_lane",
            $"vector_{laneCount}_lane_accumulators_then_ascending_lane_sum_then_scalar_tail",
            $"vector_{laneCount}_lane_accumulators_then_ascending_lane_sum_then_scalar_tail",
            $"independent_rows_column_vector_{laneCount}_lane_tiles_then_shared_ascending_blocked_fma_ge8",
            $"independent_batch_rows_output_ascending_vector_{laneCount}_lane_shared_dot_blocked_fma_ge8;"
                + $"input_gradient_row_column_vector_{laneCount}_lane_tiles_blocked_fma_ge8;"
                + $"independent_parameter_rows_batch_ascending_vector_{laneCount}_lane_blocked_fma_ge8_accumulation",
            $"batch_ascending_vector_{laneCount}_lane_accumulation",
            $"vector_{laneCount}_lane_max_sum_normalize_with_scalar_mathf_exp_log",
            $"vector_{laneCount}_lane_chunk_max_then_ascending_lane_max_then_scalar_tail;"
                + $"scalar_mathf_exp;vector_{laneCount}_lane_chunk_sum_then_ascending_lane_sum_then_scalar_tail",
            "batch_ascending_fp32_row_loss_sum_then_divide"
        );
    }
}

/// <summary>Typed per-operation evidence for route, layout, and cache identity.</summary>
internal sealed class KernelExecutionReceipt
{
    private readonly ReadOnlyCollection<TensorViewClass> inputViewClasses;

    internal KernelExecutionReceipt(
        string operationId,
        KernelExecutionScope scope,
        KernelExecutionRoute route,
        ReadOnlySpan<TensorViewClass> inputViewClasses,
        ulong? cacheSequence
    )
    {
        OperationId = !string.IsNullOrWhiteSpace(operationId)
            ? operationId
            : throw new ArgumentException("Kernel operation identity must be nonempty.", nameof(operationId));
        Scope = scope ?? throw new ArgumentNullException(nameof(scope));
        Route = route ?? throw new ArgumentNullException(nameof(route));
        this.inputViewClasses = Array.AsReadOnly(inputViewClasses.ToArray());
        CacheSequence = cacheSequence;
        ExecutionDisposition = "direct_execution";
        MaterializationRecordCount = 0;
    }

    internal string OperationId { get; }

    internal KernelExecutionScope Scope { get; }

    internal KernelExecutionRoute Route { get; }

    internal IReadOnlyList<TensorViewClass> InputViewClasses => inputViewClasses;

    internal string ExecutionDisposition { get; }

    internal ulong? CacheSequence { get; }

    internal int MaterializationRecordCount { get; }
}

/// <summary>One operation value paired with its complete execution receipt.</summary>
internal sealed class KernelExecution<TValue>
{
    private readonly ReadOnlyCollection<KernelExecutionReceipt> receipts;

    internal KernelExecution(TValue value, KernelExecutionReceipt receipt)
        : this(value, [receipt]) { }

    internal KernelExecution(TValue value, IReadOnlyList<KernelExecutionReceipt> receipts)
    {
        Value = value;
        ArgumentNullException.ThrowIfNull(receipts);
        if (receipts.Count == 0)
        {
            throw new ArgumentException("Kernel execution must retain at least one leaf receipt.", nameof(receipts));
        }

        KernelExecutionReceipt[] captured = new KernelExecutionReceipt[receipts.Count];
        for (int index = 0; index < captured.Length; index++)
        {
            captured[index] = receipts[index]
                ?? throw new ArgumentException("Kernel execution cannot retain a null leaf receipt.", nameof(receipts));
        }

        this.receipts = Array.AsReadOnly(captured);
    }

    internal KernelExecutionReceipt Receipt => receipts[0];

    internal IReadOnlyList<KernelExecutionReceipt> Receipts => receipts;

    internal TValue Value { get; }
}

/// <summary>One forward value, its engine-owned cache, and execution receipt.</summary>
internal sealed record KernelForwardExecution<TValue, TCache>(
    TValue Value,
    TCache Cache,
    KernelExecutionReceipt Receipt
);
