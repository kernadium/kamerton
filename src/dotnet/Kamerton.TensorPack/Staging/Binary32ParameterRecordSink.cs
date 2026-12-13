using System;
using System.IO;
using Kamerton.Contracts.Semantics;

namespace Kamerton.TensorPack.Staging;

/// <summary>One expected physical fp32 checkpoint record and its logical parameter index.</summary>
internal readonly record struct Binary32ExpectedRecord(int ParameterIndex, string CanonicalName, TensorShape Shape);

/// <summary>Stages a complete binary32 parameter TensorPack into private arrays in canonical name order.</summary>
internal abstract class Binary32ParameterRecordSink : ITensorPackStagedRecordSink
{
    private readonly Func<string, Exception> createError;
    private readonly float[]?[] decodedValues;
    private readonly Binary32ExpectedRecord[] expectedRecords;
    private bool aborted;
    private bool candidateCreated;
    private bool committed;
    private bool released;
    private int nextRecordIndex;

    protected Binary32ParameterRecordSink(
        int recordCount,
        Func<int, Binary32ExpectedRecord> getRecord,
        Func<string, Exception> createError
    )
    {
        ArgumentNullException.ThrowIfNull(getRecord);
        this.createError = createError ?? throw new ArgumentNullException(nameof(createError));
        expectedRecords = new Binary32ExpectedRecord[recordCount];
        for (int index = 0; index < recordCount; index++)
        {
            expectedRecords[index] = getRecord(index);
        }

        Array.Sort(expectedRecords, static (left, right) =>
            string.CompareOrdinal(left.CanonicalName, right.CanonicalName)
        );
        decodedValues = new float[]?[recordCount];
    }

    public Stream OpenRecord(TensorPackRecordDescriptor descriptor)
    {
        ArgumentNullException.ThrowIfNull(descriptor);
        EnsureWritable();
        if (nextRecordIndex >= expectedRecords.Length)
        {
            throw createError("Engine-state TensorPack contains an unexpected extra parameter.");
        }

        Binary32ExpectedRecord expected = expectedRecords[nextRecordIndex];
        RequireDescriptor(expected, descriptor);
        float[] values = new float[checked((int)expected.Shape.ElementCount)];
        decodedValues[nextRecordIndex++] = values;
        return new TensorPackBinary32WriteStream(values, descriptor.PayloadByteCount, "Engine-state");
    }

    public void Commit()
    {
        EnsureWritable();
        if (nextRecordIndex != expectedRecords.Length)
        {
            throw createError("Engine-state TensorPack parameter inventory is incomplete.");
        }

        committed = true;
    }

    public void Abort()
    {
        if (released || aborted)
        {
            return;
        }

        ClearValues();
        aborted = true;
        committed = false;
    }

    internal void DestroyCandidate()
    {
        if (!candidateCreated || released)
        {
            throw new InvalidOperationException("Engine-state candidate is not privately owned.");
        }

        ClearValues();
        aborted = true;
    }

    protected TEntry[] CaptureCandidateEntries<TEntry>(Func<int, float[], TEntry> createEntry)
    {
        ArgumentNullException.ThrowIfNull(createEntry);
        if (!committed || aborted || candidateCreated)
        {
            throw new InvalidOperationException(
                "Engine-state records must authenticate exactly once before candidate creation."
            );
        }

        TEntry[] entries = new TEntry[expectedRecords.Length];
        for (int physicalIndex = 0; physicalIndex < expectedRecords.Length; physicalIndex++)
        {
            Binary32ExpectedRecord expected = expectedRecords[physicalIndex];
            float[] values = decodedValues[physicalIndex]
                ?? throw new InvalidOperationException("Authenticated parameter record is missing.");
            entries[expected.ParameterIndex] = createEntry(expected.ParameterIndex, values);
        }

        candidateCreated = true;
        return entries;
    }

    protected void ClearStagedValues()
    {
        if (!candidateCreated || aborted || released)
        {
            throw new InvalidOperationException("Engine-state candidate cannot be released.");
        }

        ClearValues();
    }

    protected void ReleaseStagedCandidate()
    {
        if (!candidateCreated || aborted || released)
        {
            throw new InvalidOperationException("Engine-state candidate cannot be released.");
        }

        released = true;
    }

    private void RequireDescriptor(Binary32ExpectedRecord expected, TensorPackRecordDescriptor actual)
    {
        ulong expectedPayloadByteCount = checked(expected.Shape.ElementCount * sizeof(float));
        if (
            !string.Equals(expected.CanonicalName, actual.Name, StringComparison.Ordinal)
            || actual.DType != ElementDType.Binary32
            || !expected.Shape.Dimensions.SequenceEqual(actual.Dimensions)
            || expected.Shape.ElementCount != actual.ElementCount
            || expectedPayloadByteCount != actual.PayloadByteCount
        )
        {
            throw createError("Engine-state TensorPack has a wrong name, order, dtype, shape, or extent.");
        }
    }

    private void ClearValues()
    {
        foreach (float[]? values in decodedValues)
        {
            if (values is not null)
            {
                Array.Clear(values);
            }
        }
    }

    private void EnsureWritable()
    {
        if (committed || aborted)
        {
            throw new InvalidOperationException("Engine-state record sink is already terminal.");
        }
    }
}
