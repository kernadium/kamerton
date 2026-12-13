using System;
using Kamerton.Contracts.Semantics;
using Kamerton.Educational.DataType;

namespace Kamerton.Educational.Engine.Parameter;

/// <summary>Privately buffers one complete ordered fp32 parameter replacement.</summary>
internal sealed class ParameterRegistryUpdate
{
    private const string TransactionDomain = "kamerton.dotnet_educational.parameter-transaction/v1";
    private readonly float[][] nextParameterValues;
    private readonly ParameterRegistry sourceRegistry;
    private bool isComplete;
    private ulong nextElementOffset;
    private int nextParameterIndex;

    private ParameterRegistryUpdate(ParameterRegistry sourceRegistry)
    {
        this.sourceRegistry = sourceRegistry;
        nextParameterValues = AllocateValues(sourceRegistry);
    }

    internal ParameterGenerationId SourceParameterGenerationId => sourceRegistry.ParameterGenerationId;

    internal static ParameterRegistryUpdate Begin(ParameterRegistry sourceRegistry)
    {
        ArgumentNullException.ThrowIfNull(sourceRegistry);
        return new ParameterRegistryUpdate(sourceRegistry);
    }

    internal void WriteParameterBlock(int parameterIndex, ulong elementOffset, ReadOnlySpan<float> values)
    {
        RequireActive();
        if (values.IsEmpty)
        {
            throw new ParameterRegistryException("Parameter update blocks must not be empty.");
        }

        if (nextParameterIndex == sourceRegistry.Count)
        {
            throw new ParameterRegistryException("Every planned parameter value has already been written.");
        }

        if (parameterIndex != nextParameterIndex || elementOffset != nextElementOffset)
        {
            throw new ParameterRegistryException(
                "Parameter update blocks must be written once in exact sequential order."
            );
        }

        float[] destination = nextParameterValues[parameterIndex];
        ulong endOffset = CheckedEndOffset(elementOffset, values.Length);
        if (endOffset > (ulong)destination.LongLength)
        {
            throw new ParameterRegistryException("Parameter update block exceeds its planned tensor extent.");
        }

        ValidateFiniteValues(values, sourceRegistry[parameterIndex].Name.CanonicalName);
        values.CopyTo(destination.AsSpan(checked((int)elementOffset), values.Length));
        nextElementOffset = endOffset;
        if (nextElementOffset == (ulong)destination.LongLength)
        {
            nextParameterIndex++;
            nextElementOffset = 0;
        }
    }

    internal ParameterRegistry Complete(string? transactionIdentity = null)
    {
        RequireActive();
        if (nextParameterIndex != sourceRegistry.Count || nextElementOffset != 0)
        {
            throw new ParameterRegistryException(
                "Parameter update cannot complete before every planned value is written."
            );
        }

        ParameterRegistryEntry[] completeEntries = new ParameterRegistryEntry[sourceRegistry.Count];
        for (int parameterIndex = 0; parameterIndex < completeEntries.Length; parameterIndex++)
        {
            ParameterRegistryEntry sourceEntry = sourceRegistry[parameterIndex];
            completeEntries[parameterIndex] = new ParameterRegistryEntry(
                sourceEntry.Name,
                TensorView.AdmitContiguous(
                    nextParameterValues[parameterIndex],
                    sourceEntry.Tensor.Shape,
                    ElementDType.Binary32
                )
            );
        }

        ParameterRegistry values = ParameterRegistry.CreateUpdated(completeEntries);
        ParameterRegistry result = values.RestoreGeneration(
            ParameterTransactionGeneration.Derive(
                TransactionDomain,
                sourceRegistry.ParameterGenerationId,
                values.Fingerprint,
                transactionIdentity
            )
        );
        isComplete = true;
        return result;
    }

    private static float[][] AllocateValues(ParameterRegistry sourceRegistry)
    {
        try
        {
            float[][] values = new float[sourceRegistry.Count][];
            for (int parameterIndex = 0; parameterIndex < values.Length; parameterIndex++)
            {
                ulong elementCount = sourceRegistry[parameterIndex].Tensor.Shape.ElementCount;
                values[parameterIndex] = new float[checked((int)elementCount)];
            }

            return values;
        }
        catch (Exception error) when (error is OverflowException or OutOfMemoryException)
        {
            throw new ParameterRegistryException(
                "Next parameter generation cannot be represented by this engine.",
                error
            );
        }
    }

    private static ulong CheckedEndOffset(ulong elementOffset, int valueCount)
    {
        try
        {
            return checked(elementOffset + (ulong)valueCount);
        }
        catch (OverflowException error)
        {
            throw new ParameterRegistryException("Parameter update block range overflows uint64.", error);
        }
    }

    private static void ValidateFiniteValues(ReadOnlySpan<float> values, string parameterName)
    {
        foreach (float value in values)
        {
            if (!float.IsFinite(value))
            {
                throw new ParameterRegistryException(
                    $"Parameter update for {parameterName} contains a nonfinite value."
                );
            }
        }
    }

    private void RequireActive()
    {
        if (isComplete)
        {
            throw new ParameterRegistryException("Parameter update is already complete and cannot be reused.");
        }
    }
}
