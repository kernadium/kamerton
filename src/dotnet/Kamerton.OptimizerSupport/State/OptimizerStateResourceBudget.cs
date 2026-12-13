using System;
using System.Collections.Generic;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.TensorPack;

namespace Kamerton.OptimizerSupport.State;

/// <summary>Derives exact constant-memory TensorPack bounds for complete optimizer state.</summary>
internal static class OptimizerStateResourceBudget<TPlan, TDescriptor, TPolicy>
    where TPlan : class, IReadOnlyList<TDescriptor>
    where TDescriptor : class, IParameterShape
    where TPolicy : struct, IOptimizerStateLayoutPolicy<TPlan, TDescriptor>
{
    internal static TensorPackResourceBudget Derive(TPlan parameterPlan, OptimizerVariant optimizerVariant)
    {
        ArgumentNullException.ThrowIfNull(parameterPlan);
        _ = OptimizerVariantContract.GetId(optimizerVariant);
        try
        {
            ResourceLayout layout = CreateResourceLayout(parameterPlan, optimizerVariant);
            ulong tensorCount = checked(
                checked((ulong)layout.BlockEntries.Length * (ulong)layout.BlockCount)
                + (ulong)layout.FixedEntries.Length
            );
            if (tensorCount > uint.MaxValue)
            {
                throw new OptimizerException("Optimizer-state TensorPack tensor count exceeds uint32.");
            }

            ulong fileByteCount = AdvanceRepeatedBlocks(
                TensorPackFormat.FileHeaderByteCount,
                layout.BlockEntries,
                layout.BlockCount
            );
            fileByteCount = AdvanceRecords(fileByteCount, layout.FixedEntries);
            ulong totalPayloadByteCount = checked(
                checked(PayloadByteCount(layout.BlockEntries) * (ulong)layout.BlockCount)
                + PayloadByteCount(layout.FixedEntries)
            );
            return new TensorPackResourceBudget(fileByteCount, checked((uint)tensorCount), totalPayloadByteCount);
        }
        catch (OverflowException error)
        {
            throw new OptimizerException("Optimizer-state TensorPack resource budget overflows uint64.", error);
        }
        catch (OutOfMemoryException error)
        {
            throw new OptimizerException("Optimizer-state resource-layout allocation failed.", error);
        }
    }

    private static ResourceLayout CreateResourceLayout(TPlan parameterPlan, OptimizerVariant optimizerVariant)
    {
        GraphParameterRegions regions = GraphParameterRegions.Admit(
            parameterPlan.Count,
            GraphParameterRegions.DescriptorsPerBlock
        );
        List<OptimizerStateRecordDescriptor> blockEntries = [];
        for (int parameterIndex = 1; parameterIndex <= GraphParameterRegions.DescriptorsPerBlock; parameterIndex++)
        {
            blockEntries.AddRange(
                OptimizerStateRecordLayout<TPlan, TDescriptor, TPolicy>.CreateParameterEntries(
                    parameterPlan[parameterIndex],
                    optimizerVariant,
                    parameterIndex
                )
            );
        }

        int finalNormalizationIndex = regions.FinalNormalizationIndex;
        int[] fixedParameterIndices = regions.HasOutputBias
            ? [0, finalNormalizationIndex, finalNormalizationIndex + 1, parameterPlan.Count - 1]
            : [0, finalNormalizationIndex, finalNormalizationIndex + 1];
        List<OptimizerStateRecordDescriptor> fixedEntries = [];
        foreach (int parameterIndex in fixedParameterIndices)
        {
            fixedEntries.AddRange(
                OptimizerStateRecordLayout<TPlan, TDescriptor, TPolicy>.CreateParameterEntries(
                    parameterPlan[parameterIndex],
                    optimizerVariant,
                    parameterIndex
                )
            );
        }

        fixedEntries.AddRange(OptimizerStateRecordInventory.CreateAgeEntries(TPolicy.CountCohorts(parameterPlan)));
        OptimizerStateRecordDescriptor[] orderedBlockEntries = [.. blockEntries];
        OptimizerStateRecordDescriptor[] orderedFixedEntries = [.. fixedEntries];
        Array.Sort(orderedBlockEntries, OptimizerStateRecordInventory.ComparePhysicalNames);
        Array.Sort(orderedFixedEntries, OptimizerStateRecordInventory.ComparePhysicalNames);
        return new ResourceLayout(orderedBlockEntries, orderedFixedEntries, regions.BlockCount);
    }

    private static ulong AdvanceRepeatedBlocks(
        ulong offset,
        OptimizerStateRecordDescriptor[] blockEntries,
        int blockCount
    )
    {
        int completedBlocks = 0;
        Dictionary<uint, BlockCyclePoint> seenRemainders = [];
        while (completedBlocks < blockCount)
        {
            uint remainder = checked((uint)(offset % TensorPackFormat.PayloadAlignmentByteCount));
            if (seenRemainders.TryGetValue(remainder, out BlockCyclePoint prior))
            {
                int cycleLength = completedBlocks - prior.CompletedBlocks;
                int jumpCount = (blockCount - completedBlocks) / cycleLength;
                if (jumpCount > 0)
                {
                    offset = checked(offset + checked((offset - prior.Offset) * (ulong)jumpCount));
                    completedBlocks = checked(completedBlocks + (cycleLength * jumpCount));
                    continue;
                }
            }
            else
            {
                seenRemainders.Add(remainder, new BlockCyclePoint(completedBlocks, offset));
            }

            offset = AdvanceRecords(offset, blockEntries);
            completedBlocks++;
        }

        return offset;
    }

    private static ulong AdvanceRecords(ulong offset, ReadOnlySpan<OptimizerStateRecordDescriptor> entries)
    {
        foreach (OptimizerStateRecordDescriptor entry in entries)
        {
            offset = checked(
                offset
                + (ulong)TensorPackFormat.TensorRecordHeaderByteCount
                + checked((ulong)entry.Shape.Rank * sizeof(ulong))
                + checked((ulong)TensorPackName.Encode(entry.Name).Length)
            );
            ulong remainder = offset % TensorPackFormat.PayloadAlignmentByteCount;
            offset = checked(
                offset
                + (
                    (TensorPackFormat.PayloadAlignmentByteCount - remainder)
                    % TensorPackFormat.PayloadAlignmentByteCount
                )
            );
            offset = checked(offset + PayloadByteCount(entry));
        }

        return offset;
    }

    private static ulong PayloadByteCount(ReadOnlySpan<OptimizerStateRecordDescriptor> entries)
    {
        ulong total = 0;
        foreach (OptimizerStateRecordDescriptor entry in entries)
        {
            total = checked(total + PayloadByteCount(entry));
        }

        return total;
    }

    private static ulong PayloadByteCount(OptimizerStateRecordDescriptor entry)
    {
        return checked(entry.Shape.ElementCount * (ulong)ElementDTypeContract.GetByteCount(entry.DType));
    }

    private readonly record struct BlockCyclePoint(int CompletedBlocks, ulong Offset);

    private sealed record ResourceLayout(
        OptimizerStateRecordDescriptor[] BlockEntries,
        OptimizerStateRecordDescriptor[] FixedEntries,
        int BlockCount
    );
}
