using System;
using System.Runtime.CompilerServices;
using System.Runtime.ExceptionServices;
using System.Threading.Tasks;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Optimized.Optimizer.Parameter;
using Kamerton.OptimizerSupport;

namespace Kamerton.Optimized.Optimizer.Q8;

/// <summary>
/// Streams one q8 parameter through compiled cohort windows while retaining private candidate
/// bytes until the enclosing transaction completes.
/// </summary>
internal static class OptimizerQ8ParameterTransition
{
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static OptimizerParameterMomentState Apply(
        OptimizerParameterUpdateContext context,
        BlockwiseQ8MomentStorage currentFirstMoment,
        BlockwiseQ8MomentStorage currentSecondMoment
    )
    {
        Q8TransitionWorkspace workspace = new(
            context.Descriptor,
            currentFirstMoment,
            currentSecondMoment,
            preserveFrozenBlocks: context.FreezeSelection.HasFrozenCohorts
        );
        int blockSize = workspace.BlockSize;
        ulong elementCount = context.Descriptor.Shape.ElementCount;
        int blockCount = checked(
            (int)((elementCount / (ulong)blockSize) + (elementCount % (ulong)blockSize == 0 ? 0UL : 1UL))
        );
        if (blockCount != workspace.BlockCount)
        {
            throw new OptimizerException("Q8 transition block inventory disagrees with its authenticated scales.");
        }

        // Blocks are independent: each reads its own window and writes its own codes, scales and parameter values.
        // The workers split the blocks into one contiguous chunk each, with scratch and cohort bindings of their own;
        // the transaction then receives the finished blocks in order, as it requires. Parallel.For, not the kernels'
        // ParallelRowExecution: the architecture rules forbid the optimizer to depend on the kernels, and this runs
        // once per q8 tensor, not once per row of every projection, so its allocation per call does not matter.
        float[] updatedParameters = context.CandidateScratch;
        int chunkCount = Math.Min(blockCount, context.WorkerCount);
        Exception?[] failures = new Exception?[chunkCount];
        Parallel.For(0, chunkCount, new ParallelOptions { MaxDegreeOfParallelism = context.WorkerCount }, chunk =>
        {
            // Chunk c of n takes the blocks from floor(blockCount * c / n) up to floor(blockCount * (c + 1) / n),
            // so the chunks are contiguous, in block order, and cover every block exactly once.
            int firstBlock = checked((int)((long)blockCount * chunk / chunkCount));
            int endBlock = checked((int)((long)blockCount * (chunk + 1) / chunkCount));
            try
            {
                Q8BlockScratch scratch = new(blockSize);
                for (int blockNumber = firstBlock; blockNumber < endBlock; blockNumber++)
                {
                    ulong elementOffset = (ulong)blockNumber * (ulong)blockSize;
                    int count = checked((int)Math.Min((ulong)blockSize, elementCount - elementOffset));
                    TransitionWindow(
                        context,
                        currentFirstMoment,
                        currentSecondMoment,
                        workspace,
                        scratch,
                        new Q8BlockWindow(blockNumber, elementOffset, count),
                        updatedParameters.AsSpan(checked((int)elementOffset), count)
                    );
                }
            }
            catch (Exception error)
            {
                failures[chunk] = error;
            }
        });

        // The first chunk that failed holds the lowest failing block, the one a single thread would have reached first.
        foreach (Exception? failure in failures)
        {
            if (failure is not null)
            {
                ExceptionDispatchInfo.Capture(failure).Throw();
            }
        }

        context.Transaction.WriteParameterBlock(
            context.ParameterIndex,
            0UL,
            updatedParameters.AsSpan(0, checked((int)elementCount))
        );

        return workspace.Complete(context.Descriptor);
    }

    private static bool ContainsActiveCohort(
        OptimizerParameterUpdateContext context,
        ReadOnlySpan<ulong> cohortOrdinals
    )
    {
        if (!context.FreezeSelection.HasFrozenCohorts)
        {
            return true;
        }

        foreach (ulong cohortOrdinal in cohortOrdinals)
        {
            if (!context.FreezeSelection.IsFrozenUnchecked(cohortOrdinal))
            {
                return true;
            }
        }

        return false;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void TransitionActiveWindow(
        OptimizerParameterUpdateContext context,
        BlockwiseQ8MomentStorage currentFirstMoment,
        BlockwiseQ8MomentStorage currentSecondMoment,
        Q8TransitionWorkspace workspace,
        Q8BlockScratch scratch,
        Q8BlockWindow window,
        Span<float> parameterValues,
        AdamWCohortUpdatePlan? uniformPlan,
        ReadOnlySpan<ulong> cohortOrdinals
    )
    {
        Span<float> gradients = scratch.GradientBlock(window.Count);
        Span<float> firstMoment = scratch.FirstMomentBlock(window.Count);
        Span<float> secondMoment = scratch.SecondMomentBlock(window.Count);
        context.Gradients.CopyGradientBlock(context.ParameterIndex, window.ElementOffset, gradients);
        int codeOffset = checked(window.BlockNumber * workspace.BlockSize);
        OptimizerQ8MomentCodec.DecodeValidatedBlock(
            currentFirstMoment.Codes.Slice(codeOffset, window.Count),
            currentFirstMoment.Scales[window.BlockNumber],
            workspace.FirstLookup.Codebook,
            firstMoment
        );
        OptimizerQ8MomentCodec.DecodeValidatedBlock(
            currentSecondMoment.Codes.Slice(codeOffset, window.Count),
            currentSecondMoment.Scales[window.BlockNumber],
            workspace.SecondLookup.Codebook,
            secondMoment
        );

        if (uniformPlan is AdamWCohortUpdatePlan plan)
        {
            AdamWUpdateLaw.ApplyBlock(
                context.ParameterUpdatePlan,
                plan,
                parameterValues,
                gradients,
                firstMoment,
                secondMoment
            );
        }
        else
        {
            ApplyMixedCohortWindow(
                context,
                scratch,
                cohortOrdinals,
                parameterValues,
                gradients,
                firstMoment,
                secondMoment
            );
        }

        workspace.FirstMomentScales[window.BlockNumber] = OptimizerQ8MomentCodec.EncodeValidatedBlock(
            OptimizerMomentKind.First,
            firstMoment,
            workspace.FirstLookup,
            workspace.FirstMomentCodes.AsSpan(codeOffset, window.Count)
        );
        workspace.SecondMomentScales[window.BlockNumber] = OptimizerQ8MomentCodec.EncodeValidatedBlock(
            OptimizerMomentKind.Second,
            secondMoment,
            workspace.SecondLookup,
            workspace.SecondMomentCodes.AsSpan(codeOffset, window.Count)
        );
    }

    private static void ApplyMixedCohortWindow(
        OptimizerParameterUpdateContext context,
        Q8BlockScratch scratch,
        ReadOnlySpan<ulong> cohortOrdinals,
        Span<float> parameterValues,
        ReadOnlySpan<float> gradients,
        Span<float> firstMoment,
        Span<float> secondMoment
    )
    {
        int index = 0;
        while (index < cohortOrdinals.Length)
        {
            ulong cohortOrdinal = cohortOrdinals[index];
            int runEnd = index + 1;
            while (runEnd < cohortOrdinals.Length && cohortOrdinals[runEnd] == cohortOrdinal)
            {
                runEnd++;
            }

            if (!context.FreezeSelection.IsFrozenUnchecked(cohortOrdinal))
            {
                int runLength = runEnd - index;
                AdamWUpdateLaw.ApplyBlock(
                    context.ParameterUpdatePlan,
                    scratch.GetCohortUpdatePlan(context, cohortOrdinal),
                    parameterValues.Slice(index, runLength),
                    gradients.Slice(index, runLength),
                    firstMoment.Slice(index, runLength),
                    secondMoment.Slice(index, runLength)
                );
            }

            index = runEnd;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void TransitionWindow(
        OptimizerParameterUpdateContext context,
        BlockwiseQ8MomentStorage currentFirstMoment,
        BlockwiseQ8MomentStorage currentSecondMoment,
        Q8TransitionWorkspace workspace,
        Q8BlockScratch scratch,
        Q8BlockWindow window,
        Span<float> parameterValues
    )
    {
        context.Parameters.CopyParameterBlock(context.ParameterIndex, window.ElementOffset, parameterValues);
        if (context.UniformActiveCohortPlan is AdamWCohortUpdatePlan uniformPlan)
        {
            TransitionActiveWindow(
                context,
                currentFirstMoment,
                currentSecondMoment,
                workspace,
                scratch,
                window,
                parameterValues,
                uniformPlan,
                []
            );
            return;
        }

        Span<ulong> cohortOrdinals = scratch.CohortOrdinals(window.Count);
        context.CohortLayout.CopyCohortOrdinals(context.ParameterIndex, window.ElementOffset, cohortOrdinals);
        if (ContainsActiveCohort(context, cohortOrdinals))
        {
            TransitionActiveWindow(
                context,
                currentFirstMoment,
                currentSecondMoment,
                workspace,
                scratch,
                window,
                parameterValues,
                uniformPlan: null,
                cohortOrdinals
            );
        }
    }
}

internal readonly record struct Q8BlockWindow(int BlockNumber, ulong ElementOffset, int Count);

internal sealed class Q8TransitionWorkspace
{
    internal Q8TransitionWorkspace(
        ParameterShapeDescriptor descriptor,
        BlockwiseQ8MomentStorage firstMoment,
        BlockwiseQ8MomentStorage secondMoment,
        bool preserveFrozenBlocks
    )
    {
        if (
            firstMoment.MomentKind != OptimizerMomentKind.First
            || secondMoment.MomentKind != OptimizerMomentKind.Second
        )
        {
            throw new OptimizerException("Q8 moment storage kinds disagree with Adam moment roles.");
        }

        BlockSize = checked((int)OptimizerParameterSemantics.BlockwiseQ8BlockSize);
        BlockCount = firstMoment.Scales.Length;
        int expectedLength = checked((int)descriptor.Shape.ElementCount);
        if (
            secondMoment.Scales.Length != BlockCount
            || firstMoment.Codes.Length != expectedLength
            || secondMoment.Codes.Length != expectedLength
        )
        {
            throw new OptimizerException("Q8 moment block inventories disagree.");
        }

        FirstLookup = Q8MomentLookupTable.For(OptimizerMomentKind.First);
        SecondLookup = Q8MomentLookupTable.For(OptimizerMomentKind.Second);
        FirstMomentCodes = AllocateOrCapture(
            firstMoment.Codes,
            descriptor.Shape.ElementCount,
            "first-moment code candidate",
            preserveFrozenBlocks
        );
        SecondMomentCodes = AllocateOrCapture(
            secondMoment.Codes,
            descriptor.Shape.ElementCount,
            "second-moment code candidate",
            preserveFrozenBlocks
        );
        FirstMomentScales = AllocateOrCapture(
            firstMoment.Scales,
            (ulong)BlockCount,
            "first-moment scale candidate",
            preserveFrozenBlocks
        );
        SecondMomentScales = AllocateOrCapture(
            secondMoment.Scales,
            (ulong)BlockCount,
            "second-moment scale candidate",
            preserveFrozenBlocks
        );
    }

    internal int BlockCount { get; }
    internal int BlockSize { get; }
    internal Q8MomentLookupTable FirstLookup { get; }
    internal byte[] FirstMomentCodes { get; }
    internal float[] FirstMomentScales { get; }
    internal Q8MomentLookupTable SecondLookup { get; }
    internal byte[] SecondMomentCodes { get; }
    internal float[] SecondMomentScales { get; }

    internal OptimizerParameterMomentState Complete(ParameterShapeDescriptor descriptor)
    {
        return new OptimizerParameterMomentState(
            descriptor.Name,
            BlockwiseQ8MomentStorage.CreateOwnedCandidate(
                descriptor,
                OptimizerMomentKind.First,
                FirstMomentCodes,
                FirstMomentScales
            ),
            BlockwiseQ8MomentStorage.CreateOwnedCandidate(
                descriptor,
                OptimizerMomentKind.Second,
                SecondMomentCodes,
                SecondMomentScales
            )
        );
    }

    private static TElement[] AllocateOrCapture<TElement>(
        ReadOnlySpan<TElement> source,
        ulong count,
        string role,
        bool preserveSource
    )
        where TElement : unmanaged
    {
        TElement[] destination = OptimizerArrayAllocation.AllocateUninitialized<TElement>(count, role);
        if (preserveSource)
        {
            source.CopyTo(destination);
        }

        return destination;
    }
}

/// <summary>Scratch and cohort bindings owned by one worker while it transitions its blocks.</summary>
internal sealed class Q8BlockScratch(int blockSize)
{
    private const int FloatScratchSectionCount = 3;
    private readonly ulong[] cohortOrdinalScratch = OptimizerArrayAllocation.Allocate<ulong>(
        (ulong)blockSize,
        "q8 cohort ordinal scratch"
    );
    private readonly float[] floatScratch = OptimizerArrayAllocation.Allocate<float>(
        checked((ulong)blockSize * FloatScratchSectionCount),
        "q8 parameter transition scratch"
    );
    private int cachedCohortIndex = -1;
    private AdamWCohortUpdatePlan cachedCohortPlan;

    internal Span<ulong> CohortOrdinals(int count)
    {
        return cohortOrdinalScratch.AsSpan(0, count);
    }

    internal Span<float> GradientBlock(int count)
    {
        return floatScratch.AsSpan(0, count);
    }

    internal Span<float> FirstMomentBlock(int count)
    {
        return floatScratch.AsSpan(blockSize, count);
    }

    internal Span<float> SecondMomentBlock(int count)
    {
        return floatScratch.AsSpan(checked(blockSize * 2), count);
    }

    internal AdamWCohortUpdatePlan GetCohortUpdatePlan(OptimizerParameterUpdateContext context, ulong cohortOrdinal)
    {
        int cohortIndex = checked((int)cohortOrdinal);
        if (cohortIndex != cachedCohortIndex)
        {
            cachedCohortPlan = context.BindCohortUpdatePlan(cohortIndex);
            cachedCohortIndex = cohortIndex;
        }

        return cachedCohortPlan;
    }
}
