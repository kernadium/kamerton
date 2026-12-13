using System;
using System.Buffers.Text;
using System.IO;
using System.Security.Cryptography;
using System.Text;

namespace Kamerton.Contracts.V1.OptimizerArtifacts;

/// <summary>Frozen byte fragments and sizing rules for the ledger wire grammar.</summary>
internal static class NeuronResetGenerationLedgerWireGrammar
{
    internal const string Schema = "kamerton.neuron-reset-generation-ledger/v1";

    internal static readonly byte[] LedgerPrefix = Encoding.ASCII.GetBytes(
        "{\"initialization_event_identity_sha256\":\""
    );
    internal static readonly byte[] EntriesPrefix = Encoding.ASCII.GetBytes("\",\"neuron_reset_generation_entries\":[");
    internal static readonly byte[] EntryPrefix = Encoding.ASCII.GetBytes("{\"block_number\":\"");
    internal static readonly byte[] EntryMiddle = Encoding.ASCII.GetBytes("\",\"intermediate_index\":\"");
    internal static readonly byte[] GenerationPrefix = Encoding.ASCII.GetBytes("\",\"neuron_reset_generation\":");
    internal static readonly byte[] LedgerSuffix = Encoding.ASCII.GetBytes($"],\"schema\":\"{Schema}\"}}");

    internal static ulong EmptyLedgerByteCount =>
        checked((ulong)LedgerPrefix.Length + 64UL + (ulong)EntriesPrefix.Length + (ulong)LedgerSuffix.Length);

    internal static ulong MeasureEntry(
        int blockNumber,
        int intermediateIndex,
        int neuronResetGeneration,
        bool hasPriorEntry
    )
    {
        return checked(
            (hasPriorEntry ? 1UL : 0UL)
            + (ulong)EntryPrefix.Length
            + (ulong)DecimalDigitCount(blockNumber)
            + (ulong)EntryMiddle.Length
            + (ulong)DecimalDigitCount(intermediateIndex)
            + (ulong)GenerationPrefix.Length
            + (ulong)DecimalDigitCount(neuronResetGeneration)
            + 1UL
        );
    }

    internal static ulong MaximumByteCount(int blockCount, ulong intermediateWidth, int maximumNeuronResetGeneration)
    {
        ulong maximumEntryCount = checked((ulong)blockCount * intermediateWidth);
        ulong maximumEntryByteCount = checked(
            (ulong)EntryPrefix.Length
            + (ulong)DecimalDigitCount(blockCount - 1)
            + (ulong)EntryMiddle.Length
            + (ulong)DecimalDigitCount(checked((int)intermediateWidth - 1))
            + (ulong)GenerationPrefix.Length
            + (ulong)DecimalDigitCount(maximumNeuronResetGeneration)
            + 1UL
        );
        ulong commaByteCount = maximumEntryCount == 0 ? 0 : maximumEntryCount - 1UL;
        return checked(EmptyLedgerByteCount + checked(maximumEntryCount * maximumEntryByteCount) + commaByteCount);
    }

    private static int DecimalDigitCount(int value)
    {
        int count = 1;
        while (value >= 10)
        {
            value /= 10;
            count++;
        }

        return count;
    }
}

/// <summary>Parses one authenticated ledger stream without deciding ledger semantics.</summary>
internal sealed class NeuronResetGenerationLedgerWireReader : IDisposable
{
    private readonly NeuronResetGenerationLedgerByteCursor cursor;
    private bool entryPendingCompletion;
    private bool entriesComplete;
    private bool headerRead;
    private int nextByte;

    internal NeuronResetGenerationLedgerWireReader(Stream source, ulong expectedByteCount, string expectedSha256)
    {
        cursor = new NeuronResetGenerationLedgerByteCursor(source, expectedByteCount, expectedSha256);
    }

    internal string ReadInitializationEventIdentitySha256()
    {
        if (headerRead)
        {
            throw new InvalidOperationException("Neuron reset ledger header was already read.");
        }

        cursor.Expect(NeuronResetGenerationLedgerWireGrammar.LedgerPrefix);
        string identity = cursor.ReadLowerSha256();
        cursor.Expect(NeuronResetGenerationLedgerWireGrammar.EntriesPrefix);
        nextByte = cursor.ReadRequiredByte();
        headerRead = true;
        entriesComplete = nextByte == ']';
        return identity;
    }

    internal bool TryReadEntry(
        int maximumBlockNumber,
        int maximumIntermediateIndex,
        int maximumNeuronResetGeneration,
        out NeuronResetGenerationLedgerWireEntry entry
    )
    {
        if (!headerRead)
        {
            throw new InvalidOperationException("Neuron reset ledger header must be read first.");
        }

        if (entriesComplete)
        {
            entry = default;
            return false;
        }

        if (entryPendingCompletion)
        {
            throw new InvalidOperationException(
                "Neuron reset ledger entry must be completed before reading another entry."
            );
        }

        if (nextByte != '{')
        {
            throw Malformed();
        }

        cursor.Expect(NeuronResetGenerationLedgerWireGrammar.EntryPrefix.AsSpan(1));
        int blockNumber = cursor.ReadCanonicalDecimal((byte)'"', maximumBlockNumber);
        cursor.Expect(NeuronResetGenerationLedgerWireGrammar.EntryMiddle.AsSpan(1));
        int intermediateIndex = cursor.ReadCanonicalDecimal((byte)'"', maximumIntermediateIndex);
        cursor.Expect(NeuronResetGenerationLedgerWireGrammar.GenerationPrefix.AsSpan(1));
        int generation = cursor.ReadCanonicalDecimal((byte)'}', maximumNeuronResetGeneration);
        entry = new NeuronResetGenerationLedgerWireEntry(blockNumber, intermediateIndex, generation);
        entryPendingCompletion = true;
        return true;
    }

    internal void CompleteEntry()
    {
        if (!entryPendingCompletion)
        {
            throw new InvalidOperationException("Neuron reset ledger entry must be read before completion.");
        }

        nextByte = cursor.ReadRequiredByte();
        if (nextByte == ']')
        {
            entriesComplete = true;
        }
        else
        {
            nextByte = nextByte == ',' ? cursor.ReadRequiredByte() : throw Malformed();
        }

        entryPendingCompletion = false;
    }

    internal void Complete()
    {
        if (!headerRead || entryPendingCompletion || !entriesComplete)
        {
            throw new InvalidOperationException("Neuron reset ledger entries must be read before completion.");
        }

        cursor.Expect(NeuronResetGenerationLedgerWireGrammar.LedgerSuffix.AsSpan(1));
        cursor.Complete();
    }

    public void Dispose()
    {
        cursor.Dispose();
    }

    private static OptimizerException Malformed()
    {
        return new OptimizerException("Neuron reset ledger must be exact canonical v1 JSON.");
    }
}

/// <summary>Emits one ledger stream while authenticating the exact bytes.</summary>
internal sealed class NeuronResetGenerationLedgerWireWriter : IDisposable
{
    private readonly Stream destination;
    private readonly IncrementalHash hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
    private ulong emittedByteCount;
    private int entryCount;
    private bool headerWritten;

    internal NeuronResetGenerationLedgerWireWriter(Stream destination)
    {
        this.destination = destination ?? throw new ArgumentNullException(nameof(destination));
        if (!destination.CanWrite)
        {
            throw new OptimizerException("Neuron reset ledger destination must be writable.");
        }
    }

    internal void WriteHeader(string initializationEventIdentitySha256)
    {
        if (headerWritten)
        {
            throw new InvalidOperationException("Neuron reset ledger header was already written.");
        }

        WriteBytes(NeuronResetGenerationLedgerWireGrammar.LedgerPrefix);
        WriteIdentity(initializationEventIdentitySha256);
        WriteBytes(NeuronResetGenerationLedgerWireGrammar.EntriesPrefix);
        headerWritten = true;
    }

    internal void WriteEntry(int blockNumber, int intermediateIndex, int neuronResetGeneration)
    {
        if (!headerWritten)
        {
            throw new InvalidOperationException("Neuron reset ledger header must be written first.");
        }

        if (entryCount != 0)
        {
            WriteByte((byte)',');
        }

        WriteBytes(NeuronResetGenerationLedgerWireGrammar.EntryPrefix);
        WriteDecimal(blockNumber);
        WriteBytes(NeuronResetGenerationLedgerWireGrammar.EntryMiddle);
        WriteDecimal(intermediateIndex);
        WriteBytes(NeuronResetGenerationLedgerWireGrammar.GenerationPrefix);
        WriteDecimal(neuronResetGeneration);
        WriteByte((byte)'}');
        entryCount++;
    }

    internal PayloadIdentity Complete()
    {
        if (!headerWritten)
        {
            throw new InvalidOperationException("Neuron reset ledger header must be written first.");
        }

        WriteBytes(NeuronResetGenerationLedgerWireGrammar.LedgerSuffix);
        return new PayloadIdentity(emittedByteCount, Convert.ToHexStringLower(hash.GetHashAndReset()));
    }

    public void Dispose()
    {
        hash.Dispose();
    }

    private void WriteDecimal(int value)
    {
        Span<byte> formatted = stackalloc byte[10];
        if (!Utf8Formatter.TryFormat(value, formatted, out int bytesWritten))
        {
            throw new InvalidOperationException("Canonical decimal formatting failed.");
        }

        WriteBytes(formatted[..bytesWritten]);
    }

    private void WriteIdentity(string identity)
    {
        Span<byte> bytes = stackalloc byte[64];
        for (int index = 0; index < bytes.Length; index++)
        {
            bytes[index] = checked((byte)identity[index]);
        }

        WriteBytes(bytes);
    }

    private void WriteByte(byte value)
    {
        destination.WriteByte(value);
        ReadOnlySpan<byte> encoded = [value];
        hash.AppendData(encoded);
        emittedByteCount++;
    }

    private void WriteBytes(ReadOnlySpan<byte> bytes)
    {
        destination.Write(bytes);
        hash.AppendData(bytes);
        emittedByteCount = checked(emittedByteCount + (ulong)bytes.Length);
    }
}
