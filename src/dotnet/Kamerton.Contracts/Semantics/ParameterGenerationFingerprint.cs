using System;
using System.Buffers.Binary;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;

namespace Kamerton.Contracts.Semantics;

/// <summary>
/// Backend-free canonical SHA-256 construction over ordered parameter names, shapes, and fp32 bits.
/// </summary>
public sealed class ParameterGenerationFingerprint : IDisposable
{
    private const int FloatByteCount = 4;
    private const int ValuesPerHashBatch = 1024;
    private IncrementalHash? digest = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
    private int entryCount;

    /// <summary>Appends exactly one canonical parameter entry in registry order.</summary>
    public void Append(string canonicalName, TensorShape shape, ReadOnlySpan<float> values)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(canonicalName);
        ArgumentNullException.ThrowIfNull(shape);
        IncrementalHash activeDigest = digest
            ?? throw new InvalidOperationException("Parameter generation fingerprint is complete.");
        if (shape.ElementCount != checked((ulong)values.Length))
        {
            throw new ArgumentException(
                "Parameter value count must equal the authenticated tensor shape.",
                nameof(values)
            );
        }

        AppendText(activeDigest, canonicalName, Encoding.UTF8);
        AppendSeparator(activeDigest);
        AppendText(activeDigest, DimensionText(shape), Encoding.ASCII);
        AppendSeparator(activeDigest);
        AppendValues(activeDigest, values);
        entryCount = checked(entryCount + 1);
    }

    /// <summary>Completes the identity only after the declared complete registry was consumed.</summary>
    public ParameterGenerationId Complete(int expectedEntryCount)
    {
        IncrementalHash activeDigest = digest
            ?? throw new InvalidOperationException("Parameter generation fingerprint is complete.");
        if (expectedEntryCount <= 0 || entryCount != expectedEntryCount)
        {
            throw new ArgumentException(
                "Fingerprint entry count does not match the complete parameter registry.",
                nameof(expectedEntryCount)
            );
        }

        byte[] sha256 = activeDigest.GetHashAndReset();
        digest = null;
        activeDigest.Dispose();
        return ParameterGenerationId.FromSha256(sha256);
    }

    /// <inheritdoc />
    public void Dispose()
    {
        digest?.Dispose();
        digest = null;
    }

    private static void AppendSeparator(IncrementalHash target)
    {
        ReadOnlySpan<byte> separator = [0];
        target.AppendData(separator);
    }

    private static void AppendText(IncrementalHash target, string value, Encoding encoding)
    {
        target.AppendData(encoding.GetBytes(value));
    }

    private static void AppendValues(IncrementalHash target, ReadOnlySpan<float> values)
    {
        if (BitConverter.IsLittleEndian)
        {
            target.AppendData(MemoryMarshal.AsBytes(values));
            return;
        }

        Span<byte> bytes = stackalloc byte[ValuesPerHashBatch * FloatByteCount];
        for (int start = 0; start < values.Length; start += ValuesPerHashBatch)
        {
            int remaining = values.Length - start;
            int count = remaining < ValuesPerHashBatch ? remaining : ValuesPerHashBatch;
            Span<byte> batch = bytes[..(count * FloatByteCount)];
            for (int relativeIndex = 0; relativeIndex < count; relativeIndex++)
            {
                uint bits = unchecked((uint)BitConverter.SingleToInt32Bits(values[start + relativeIndex]));
                BinaryPrimitives.WriteUInt32LittleEndian(
                    batch.Slice(relativeIndex * FloatByteCount, FloatByteCount),
                    bits
                );
            }

            target.AppendData(batch);
        }
    }

    private static string DimensionText(TensorShape shape)
    {
        StringBuilder text = new();
        for (int axis = 0; axis < shape.Rank; axis++)
        {
            if (axis > 0)
            {
                text.Append(',');
            }

            text.Append(shape[axis].ToString(CultureInfo.InvariantCulture));
        }

        return text.ToString();
    }
}
