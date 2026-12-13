using System;
using System.Collections.Generic;
using System.Collections.ObjectModel;
using System.Numerics;
using System.Threading;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Kernels;
using Kamerton.Optimized.Kernels.Kernel;
using Kamerton.Optimized.Kernels.KernelSet;

namespace Kamerton.Optimized.Engine;

/// <summary>Exact block intermediates and leaf-cache authorities retained for backward.</summary>
internal sealed record OptimizedBlockActivation<TStorage>(
    int BlockNumber,
    RmsNormForwardCache<TStorage> Normalization,
    FloatTensor<TStorage> Normalized,
    FloatTensor<TStorage> UpProjection,
    SwiGluForwardCache<TStorage> SwiGlu,
    FloatTensor<TStorage> GatedActivation
)
    where TStorage : unmanaged, IFloatingPointIeee754<TStorage>;

/// <summary>Final normalization and output-head cache retained for backward.</summary>
internal sealed record OptimizedFinalActivation<TStorage>(
    RmsNormForwardCache<TStorage> Normalization,
    FloatTensor<TStorage> Normalized,
    DenseForwardCache<TStorage>? DenseOutput
)
    where TStorage : unmanaged, IFloatingPointIeee754<TStorage>;

/// <summary>Engine-owned, generation-bound authority for exactly one reverse evaluation.</summary>
internal sealed class OptimizedActivationCache<TStorage>
    where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
{
    private readonly object engineOwnerIdentity;
    private readonly ConfigurationRecord configuration;
    private readonly WorkloadConfiguration workload;
    private int consumed;

    internal OptimizedActivationCache(
        object engineOwnerIdentity,
        ConfigurationRecord configuration,
        WorkloadConfiguration workload,
        KernelExecutionScope scope,
        FloatTensor<TStorage> input,
        FloatTensor<TStorage> output,
        OptimizedBlockActivation<TStorage>[] blocks,
        OptimizedFinalActivation<TStorage> finalActivation
    )
    {
        this.engineOwnerIdentity = engineOwnerIdentity ?? throw new ArgumentNullException(nameof(engineOwnerIdentity));
        this.configuration = configuration ?? throw new ArgumentNullException(nameof(configuration));
        this.workload = workload ?? throw new ArgumentNullException(nameof(workload));
        Scope = scope ?? throw new ArgumentNullException(nameof(scope));
        Input = input ?? throw new ArgumentNullException(nameof(input));
        Output = output ?? throw new ArgumentNullException(nameof(output));
        ArgumentNullException.ThrowIfNull(blocks);
        Blocks = Array.AsReadOnly((OptimizedBlockActivation<TStorage>[])blocks.Clone());
        FinalActivation = finalActivation ?? throw new ArgumentNullException(nameof(finalActivation));
    }

    internal IReadOnlyList<OptimizedBlockActivation<TStorage>> Blocks { get; }

    internal OptimizedFinalActivation<TStorage> FinalActivation { get; }

    internal FloatTensor<TStorage> Input { get; }

    internal FloatTensor<TStorage> Output { get; }

    internal KernelExecutionScope Scope { get; }

    // An opaque identity preserves exact cache binding without retaining activation tensors in backward results.
    internal object InspectionIdentity { get; } = new();

    internal void RequireAuthority(
        object expectedEngineOwner,
        ConfigurationRecord expectedConfiguration,
        WorkloadConfiguration expectedWorkload,
        BatchIdentity batchIdentity,
        ParameterGenerationId parameterGenerationId
    )
    {
        ArgumentNullException.ThrowIfNull(expectedEngineOwner);
        ArgumentNullException.ThrowIfNull(expectedConfiguration);
        ArgumentNullException.ThrowIfNull(expectedWorkload);
        if (
            !HasBinding(expectedEngineOwner, expectedConfiguration, expectedWorkload, parameterGenerationId)
            || Scope.BatchIdentity != batchIdentity
            || Volatile.Read(ref consumed) != 0
        )
        {
            throw new KernelException(
                KernelException.StaleOrMissingCache,
                "Activation cache is foreign, stale, or already consumed."
            );
        }
    }

    internal void CommitConsumption()
    {
        Volatile.Write(ref consumed, 1);
    }

    /// <summary>Read-only evidence admission does not consume or restore backward authority.</summary>
    internal void RequireInspectionAuthority(
        object expectedEngineOwner,
        ConfigurationRecord expectedConfiguration,
        WorkloadConfiguration expectedWorkload,
        ParameterGenerationId parameterGenerationId
    )
    {
        if (!HasBinding(expectedEngineOwner, expectedConfiguration, expectedWorkload, parameterGenerationId))
        {
            throw new KernelException(
                KernelException.StaleOrMissingCache,
                "Diagnostic cache is foreign or belongs to another configuration, workload or generation."
            );
        }
    }

    private bool HasBinding(
        object expectedEngineOwner,
        ConfigurationRecord expectedConfiguration,
        WorkloadConfiguration expectedWorkload,
        ParameterGenerationId parameterGenerationId
    )
    {
        return ReferenceEquals(engineOwnerIdentity, expectedEngineOwner)
            && configuration == expectedConfiguration
            && workload == expectedWorkload
            && Scope.ParameterGenerationId == parameterGenerationId;
    }
}

/// <summary>Immutable graph-level receipt over one exact kernel route and operation sequence.</summary>
internal sealed class OptimizedGraphReceipt
{
    private readonly ReadOnlyCollection<KernelExecutionReceipt> leafReceipts;
    private readonly ReadOnlyCollection<string> kernelOperations;

    internal OptimizedGraphReceipt(
        string operationId,
        KernelExecutionScope scope,
        KernelExecutionRoute route,
        IReadOnlyList<KernelExecutionReceipt> leafReceipts
    )
    {
        OperationId = !string.IsNullOrWhiteSpace(operationId)
            ? operationId
            : throw new ArgumentException("Graph operation identity must be nonempty.", nameof(operationId));
        Scope = scope ?? throw new ArgumentNullException(nameof(scope));
        Route = route ?? throw new ArgumentNullException(nameof(route));
        ArgumentNullException.ThrowIfNull(leafReceipts);
        KernelExecutionReceipt[] capturedReceipts = new KernelExecutionReceipt[leafReceipts.Count];
        string[] capturedOperations = new string[leafReceipts.Count];
        for (int index = 0; index < capturedReceipts.Length; index++)
        {
            KernelExecutionReceipt receipt = leafReceipts[index]
                ?? throw new ArgumentException(
                    "Graph receipt cannot contain a null leaf receipt.",
                    nameof(leafReceipts)
                );
            if (receipt.Scope != scope || receipt.Route != route)
            {
                throw new ArgumentException(
                    "Graph leaf receipt scope or route does not match its graph receipt.",
                    nameof(leafReceipts)
                );
            }

            capturedReceipts[index] = receipt;
            capturedOperations[index] = receipt.OperationId;
        }

        this.leafReceipts = Array.AsReadOnly(capturedReceipts);
        kernelOperations = Array.AsReadOnly(capturedOperations);
    }

    internal IReadOnlyList<KernelExecutionReceipt> LeafReceipts => leafReceipts;

    internal IReadOnlyList<string> KernelOperations => kernelOperations;

    internal string OperationId { get; }

    internal KernelExecutionRoute Route { get; }

    internal KernelExecutionScope Scope { get; }
}
