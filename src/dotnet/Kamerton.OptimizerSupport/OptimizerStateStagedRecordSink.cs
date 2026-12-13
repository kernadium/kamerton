using System;
using System.IO;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.TensorPack;

namespace Kamerton.OptimizerSupport;

/// <summary>Decodes a complete TensorPack directly into one private semantic state candidate.</summary>
internal sealed class OptimizerStateStagedRecordSink : ITensorPackStagedRecordSink
{
    private readonly OptimizerStateDecodedRecord?[] decodedRecords;
    private readonly OptimizerStateRecordDescriptor[] expectedRecords;
    private bool aborted;
    private bool committed;
    private int nextRecordIndex;

    internal OptimizerStateStagedRecordSink(OptimizerStateRecordDescriptor[] expectedRecords)
    {
        ArgumentNullException.ThrowIfNull(expectedRecords);
        this.expectedRecords = expectedRecords;
        decodedRecords = new OptimizerStateDecodedRecord?[expectedRecords.Length];
    }

    public Stream OpenRecord(TensorPackRecordDescriptor descriptor)
    {
        ArgumentNullException.ThrowIfNull(descriptor);
        EnsureWritable();
        if (nextRecordIndex >= expectedRecords.Length)
        {
            throw new OptimizerException("Optimizer-state TensorPack has an unexpected extra record.");
        }

        OptimizerStateRecordDescriptor expected = expectedRecords[nextRecordIndex];
        RequireDescriptor(expected, descriptor);
        OptimizerStateDecodedRecord decoded = new(expected);
        decodedRecords[nextRecordIndex++] = decoded;
        return new OptimizerStateDecodedWriteStream(decoded, descriptor.PayloadByteCount);
    }

    public void Commit()
    {
        EnsureWritable();
        if (nextRecordIndex != expectedRecords.Length)
        {
            throw new OptimizerException("Optimizer-state TensorPack inventory is incomplete.");
        }

        foreach (OptimizerStateDecodedRecord? record in decodedRecords)
        {
            if (record is null || !record.IsComplete)
            {
                throw new OptimizerException("Optimizer-state TensorPack record staging is incomplete.");
            }
        }

        committed = true;
    }

    public void Abort()
    {
        if (aborted)
        {
            return;
        }

        foreach (OptimizerStateDecodedRecord? record in decodedRecords)
        {
            record?.Clear();
        }

        aborted = true;
        committed = false;
    }

    internal OptimizerStateDecodedRecord[] GetAuthenticatedRecords()
    {
        if (!committed || aborted)
        {
            throw new InvalidOperationException(
                "Optimizer-state records must authenticate before candidate construction."
            );
        }

        OptimizerStateDecodedRecord[] records = new OptimizerStateDecodedRecord[decodedRecords.Length];
        for (int recordIndex = 0; recordIndex < records.Length; recordIndex++)
        {
            records[recordIndex] = decodedRecords[recordIndex]
                ?? throw new InvalidOperationException("Authenticated record is missing.");
        }

        return records;
    }

    private static void RequireDescriptor(OptimizerStateRecordDescriptor expected, TensorPackRecordDescriptor observed)
    {
        ulong expectedPayloadByteCount = checked(
            expected.Shape.ElementCount * (ulong)ElementDTypeContract.GetByteCount(expected.DType)
        );
        if (
            !string.Equals(expected.Name, observed.Name, StringComparison.Ordinal)
            || expected.DType != observed.DType
            || !expected.Shape.Dimensions.SequenceEqual(observed.Dimensions)
            || expected.Shape.ElementCount != observed.ElementCount
            || expectedPayloadByteCount != observed.PayloadByteCount
        )
        {
            throw new OptimizerException(
                "Optimizer-state TensorPack inventory has a wrong name, order, dtype, or shape."
            );
        }
    }

    private void EnsureWritable()
    {
        if (committed || aborted)
        {
            throw new InvalidOperationException("Optimizer-state record sink is already terminal.");
        }
    }
}
