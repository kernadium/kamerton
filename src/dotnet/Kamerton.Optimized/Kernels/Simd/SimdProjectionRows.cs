using System;
using System.Numerics;
using System.Runtime.CompilerServices;

namespace Kamerton.Optimized.Kernels.Simd;

/// <summary>Memory-bounded parallel ownership of projection output and parameter rows.</summary>
internal static partial class SimdProjectionExecution
{
    internal static void ProjectRows<TStorage>(
        ReadOnlyMemory<TStorage> input,
        int batchSize,
        int inputWidth,
        ReadOnlyMemory<TStorage> weight,
        int outputWidth,
        Memory<TStorage> destination,
        int maximumDegree = 0,
        PreparedProjectionRows<TStorage>? prepared = null,
        SimdGemmWorkspace? workspace = null
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        ProjectRowsWithBias(
            input,
            batchSize,
            inputWidth,
            weight,
            outputWidth,
            default,
            destination,
            maximumDegree,
            prepared,
            workspace
        );
    }

    internal static void ProjectRowsWithBias<TStorage>(
        ReadOnlyMemory<TStorage> input,
        int batchSize,
        int inputWidth,
        ReadOnlyMemory<TStorage> weight,
        int outputWidth,
        ReadOnlyMemory<TStorage> bias,
        Memory<TStorage> destination,
        int maximumDegree = 0,
        PreparedProjectionRows<TStorage>? prepared = null,
        SimdGemmWorkspace? workspace = null
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        SimdExecution.RequireAvailable();
        if (
            input.Length != checked(batchSize * inputWidth)
            || weight.Length != checked(outputWidth * inputWidth)
            || destination.Length != checked(batchSize * outputWidth)
            || (!bias.IsEmpty && bias.Length != outputWidth)
        )
        {
            throw new ArgumentException("Projection storage does not match its declared dimensions.");
        }

        if (prepared is not null)
        {
            prepared.Run(input, inputWidth, weight, outputWidth, bias, destination, batchSize);
            return;
        }

        if (SimdGemmRowBlockedExecution.ShouldUseBlockedForward(batchSize, inputWidth, outputWidth))
        {
            SimdGemmRowBlockedExecution.ExecuteForward(
                input,
                batchSize,
                inputWidth,
                weight,
                outputWidth,
                bias,
                destination,
                maximumDegree,
                workspace
            );
            return;
        }

        if (TryProjectByFeatures(input, batchSize, inputWidth, weight, outputWidth, bias, destination, maximumDegree))
        {
            return;
        }

        ProjectByRowsUnprepared(input, batchSize, inputWidth, weight, outputWidth, bias, destination, maximumDegree);
    }

    private static void ProjectByRowsUnprepared<TStorage>(
        ReadOnlyMemory<TStorage> input,
        int batchSize,
        int inputWidth,
        ReadOnlyMemory<TStorage> weight,
        int outputWidth,
        ReadOnlyMemory<TStorage> bias,
        Memory<TStorage> destination,
        int maximumDegree
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        ParallelRowExecution.ForEach(batchSize, maximumDegree, row =>
            ProjectWithBias(
                input.Span.Slice(checked(row * inputWidth), inputWidth),
                1,
                inputWidth,
                weight.Span,
                outputWidth,
                bias.Span,
                destination.Span.Slice(checked(row * outputWidth), outputWidth)
            )
        );
    }

    internal static bool ShouldPartitionByFeatures(int batchSize, int outputWidth, int maximumDegree, out int owners)
    {
        int desiredWorkers = ParallelRowExecution.EffectiveDegree(int.MaxValue, maximumDegree);
        owners = ParallelRowExecution.EffectiveDegree(outputWidth, maximumDegree);
        // Feature partitioning scales small batches (including batchSize = 1..4) across up to all physical cores
        // and preserves four-row Dot4 weight reuse whenever feature width can feed every worker.
        return outputWidth >= 2 && owners > 1 && (owners >= desiredWorkers || owners > batchSize);
    }

    private static bool TryProjectByFeatures<TStorage>(
        ReadOnlyMemory<TStorage> input,
        int batchSize,
        int inputWidth,
        ReadOnlyMemory<TStorage> weight,
        int outputWidth,
        ReadOnlyMemory<TStorage> bias,
        Memory<TStorage> destination,
        int maximumDegree
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        if (!ShouldPartitionByFeatures(batchSize, outputWidth, maximumDegree, out int owners))
        {
            return false;
        }

        ParallelRowExecution.ForEach(owners, owners, owner =>
        {
            int firstFeature = checked((int)((long)outputWidth * owner / owners));
            int endFeature = checked((int)((long)outputWidth * (owner + 1) / owners));
            ProjectFeatureRange(
                input.Span,
                batchSize,
                inputWidth,
                weight.Span,
                outputWidth,
                bias.Span,
                destination.Span,
                firstFeature,
                endFeature
            );
        });
        return true;
    }

    internal static void AccumulateProjectionGradientRows<TStorage>(
        ReadOnlyMemory<TStorage> input,
        int batchSize,
        int inputWidth,
        ReadOnlyMemory<TStorage> resultGradient,
        int outputWidth,
        Memory<float> weightGradient,
        int maximumDegree = 0,
        bool overwrite = false,
        SimdGemmWorkspace? workspace = null
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        AccumulateDenseGradientRows(
            input,
            batchSize,
            inputWidth,
            resultGradient,
            outputWidth,
            weightGradient,
            default,
            maximumDegree,
            overwrite,
            workspace
        );
    }

    internal static void AccumulateDenseGradientRows<TStorage>(
        ReadOnlyMemory<TStorage> input,
        int batchSize,
        int inputWidth,
        ReadOnlyMemory<TStorage> resultGradient,
        int outputWidth,
        Memory<float> weightGradient,
        Memory<float> biasGradient,
        int maximumDegree = 0,
        bool overwrite = false,
        SimdGemmWorkspace? workspace = null
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        SimdExecution.RequireAvailable();
        RequireProjectionGradientExtents(
            input.Span,
            batchSize,
            inputWidth,
            resultGradient.Span,
            outputWidth,
            weightGradient.Span,
            biasGradient.Span,
            !biasGradient.IsEmpty
        );
        if (SimdGemmBlockedExecution.ShouldUseBlockedWeightGradient(batchSize, outputWidth))
        {
            SimdGemmBlockedExecution.AccumulateWeightGradients(
                input,
                batchSize,
                inputWidth,
                resultGradient,
                outputWidth,
                weightGradient,
                biasGradient,
                maximumDegree,
                overwrite,
                workspace
            );
            return;
        }

        bool useFma = batchSize >= SimdGemmTileSizes.BlockedBatchThreshold;
        ParallelRowExecution.ForEach(outputWidth, maximumDegree, feature =>
            AccumulateGradientFeature(
                input.Span,
                batchSize,
                inputWidth,
                resultGradient.Span,
                outputWidth,
                weightGradient.Span,
                biasGradient.Span,
                feature,
                overwrite,
                useFma
            )
        );
    }
}

/// <summary>Per-owner projection callbacks and joined scheduler setup; arithmetic stays shared.</summary>
internal sealed class PreparedProjectionRows<TStorage>
    where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
{
    private readonly int batchSize;
    private readonly int maximumDegree;
    private readonly int preparedFeatureOwners;
    private readonly PreparedRowExecution? rows;
    private readonly PreparedRowExecution? featureWorkers;
    private readonly SimdGemmWorkspace? gemmWorkspace;
    private readonly Action<int> executeRow;
    private readonly Action<int> executeFeaturePartition;
    private readonly Action<int> executeBlockedForward;
    private ReadOnlyMemory<TStorage> input;
    private ReadOnlyMemory<TStorage> weight;
    private ReadOnlyMemory<TStorage> bias;
    private Memory<TStorage> destination;
    private SimdGemmWorkerBuffers[]? activeBlockedWorkers;
    private int inputWidth;
    private int outputWidth;
    private int activeFeatureOwners;
    private int activeBlockedOwners;
    private int active;

    internal PreparedProjectionRows(
        int batchSize,
        int maximumDegree = 0,
        int outputWidth = 0,
        SimdGemmWorkspace? gemmWorkspace = null
    )
    {
        this.batchSize = batchSize;
        this.maximumDegree = maximumDegree;
        this.gemmWorkspace =
            batchSize >= SimdGemmTileSizes.BlockedBatchThreshold ? gemmWorkspace ?? new SimdGemmWorkspace() : null;
        if (batchSize < SimdGemmTileSizes.BlockedBatchThreshold)
        {
            if (outputWidth > 0)
            {
                if (
                    SimdProjectionExecution.ShouldPartitionByFeatures(
                        batchSize,
                        outputWidth,
                        maximumDegree,
                        out int owners
                    )
                )
                {
                    preparedFeatureOwners = owners;
                    featureWorkers = new PreparedRowExecution(owners, maximumDegree);
                }
                else
                {
                    rows = new PreparedRowExecution(batchSize, maximumDegree);
                }
            }
            else
            {
                preparedFeatureOwners = ParallelRowExecution.EffectiveDegree(int.MaxValue, maximumDegree);
                rows = new PreparedRowExecution(batchSize, maximumDegree);
                featureWorkers = new PreparedRowExecution(preparedFeatureOwners, maximumDegree);
            }
        }

        executeRow = ExecuteRow;
        executeFeaturePartition = ExecuteFeaturePartition;
        executeBlockedForward = ExecuteBlockedForward;
    }

    internal void Run(
        ReadOnlyMemory<TStorage> input,
        int inputWidth,
        ReadOnlyMemory<TStorage> weight,
        int outputWidth,
        ReadOnlyMemory<TStorage> bias,
        Memory<TStorage> destination,
        int batchSize
    )
    {
        if (batchSize != this.batchSize)
        {
            throw new ArgumentException("Prepared projection batch size differs.", nameof(batchSize));
        }

        if (System.Threading.Interlocked.CompareExchange(ref active, 1, 0) != 0)
        {
            throw new InvalidOperationException("Prepared projection is already active.");
        }

        try
        {
            this.input = input;
            this.weight = weight;
            this.bias = bias;
            this.destination = destination;
            this.inputWidth = inputWidth;
            this.outputWidth = outputWidth;
            if (SimdGemmRowBlockedExecution.ShouldUseBlockedForward(batchSize, inputWidth, outputWidth))
            {
                RunBlocked();
            }
            else
            {
                RunDirect();
            }
        }
        finally
        {
            this.input = default;
            this.weight = default;
            this.bias = default;
            this.destination = default;
            activeBlockedWorkers = null;
            System.Threading.Volatile.Write(ref active, 0);
        }
    }

    private void RunBlocked()
    {
        int owners = ParallelRowExecution.EffectiveDegree(batchSize, maximumDegree);
        using SimdGemmBufferLease lease = SimdGemmWorkspace.Acquire(gemmWorkspace, owners);
        activeBlockedOwners = owners;
        activeBlockedWorkers = lease.Workers;
        lease.RunOwners(owners, executeBlockedForward);
    }

    private void RunDirect()
    {
        if (SimdProjectionExecution.ShouldPartitionByFeatures(batchSize, outputWidth, maximumDegree, out int owners))
        {
            activeFeatureOwners = owners;
            if (featureWorkers is not null && owners == preparedFeatureOwners)
            {
                featureWorkers.Run(executeFeaturePartition);
            }
            else
            {
                ParallelRowExecution.ForEach(owners, owners, executeFeaturePartition);
            }
        }
        else if (rows is not null)
        {
            rows.Run(executeRow);
        }
        else
        {
            ParallelRowExecution.ForEach(batchSize, maximumDegree, executeRow);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void ExecuteBlockedForward(int owner)
    {
        SimdGemmRowBlockedDriver.ExecuteOwnerSlice(
            input.Span,
            batchSize,
            inputWidth,
            weight.Span,
            outputWidth,
            bias.Span,
            destination.Span,
            owner,
            activeBlockedOwners,
            rightIsTransposed: true,
            useWide: SimdFloatVector.UseWide,
            activeBlockedWorkers![owner]
        );
    }

    // Optimized at its first call: the workers run it for each batch row of every projection, and tiered
    // compilation kept it unoptimized for seconds in a fresh process.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void ExecuteRow(int row)
    {
        SimdProjectionExecution.ProjectWithBias(
            input.Span.Slice(checked(row * inputWidth), inputWidth),
            1,
            inputWidth,
            weight.Span,
            outputWidth,
            bias.Span,
            destination.Span.Slice(checked(row * outputWidth), outputWidth)
        );
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void ExecuteFeaturePartition(int owner)
    {
        int firstFeature = checked((int)((long)outputWidth * owner / activeFeatureOwners));
        int endFeature = checked((int)((long)outputWidth * (owner + 1) / activeFeatureOwners));
        SimdProjectionExecution.ProjectFeatureRange(
            input.Span,
            batchSize,
            inputWidth,
            weight.Span,
            outputWidth,
            bias.Span,
            destination.Span,
            firstFeature,
            endFeature
        );
    }
}
