using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.Globalization;
using System.Security.Cryptography;
using System.Text;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;

namespace Kamerton.Diagnostics.CompletedReset;

internal static class CompletedResetValidationPrimitives
{
    private const int HashBufferByteCount = 4096;
    internal const string Binary32Representation = "binary32";
    internal const string BlockwiseQ8Representation = "blockwise_q8";
    internal const string ResetSliceDigestDomain = "kamerton.neuron-reset-slice/v1\0";
    internal const ulong BlockwiseQ8BlockSize = 256;
    internal const ulong BlockwiseQ8ElementThreshold = 4096;
    internal const int MaximumResetGeneration = 30_023_997;

    internal static string ExpectedRepresentation(string optimizerVariantId, IGraphParameterMetadata descriptor)
    {
        bool isMatrixWeight =
            descriptor.GraphRole
            is GraphParameterRole.InputProjectionWeight
                or GraphParameterRole.BlockUpProjectionWeight
                or GraphParameterRole.BlockGateProjectionWeight
                or GraphParameterRole.BlockDownProjectionWeight
                or GraphParameterRole.OutputProjectionWeight;
        bool usesQ8 =
            string.Equals(optimizerVariantId, "hybrid_blockwise_adamw8bit", StringComparison.Ordinal)
            && isMatrixWeight
            && descriptor.Shape.ElementCount >= BlockwiseQ8ElementThreshold;
        return usesQ8 ? BlockwiseQ8Representation : Binary32Representation;
    }

    internal static int FindParameter<TDescriptor>(
        IReadOnlyList<TDescriptor> parameterPlan,
        GraphParameterRole role,
        int blockNumber
    )
        where TDescriptor : IGraphParameterMetadata
    {
        for (int index = 0; index < parameterPlan.Count; index++)
        {
            TDescriptor descriptor = parameterPlan[index];
            if (descriptor.GraphRole == role && descriptor.BlockOrdinal == blockNumber)
            {
                return index;
            }
        }

        throw Failure(
            CompletedResetValidationRule.SelectedParameterMaterial,
            "Reset event names a parameter slice outside the graph plan."
        );
    }

    internal static ulong ExpectedCohortCount(ModelConfiguration configuration)
    {
        return checked(
            checked(2UL * (ulong)configuration.ModelWidth)
            + checked(
                (ulong)configuration.BlockCount
                * checked((ulong)configuration.ModelWidth + (ulong)configuration.IntermediateWidth)
            )
            + (ulong)configuration.OutputWidth
        );
    }

    internal static ulong IntermediateCohortOrdinal(
        ModelConfiguration configuration,
        int blockNumber,
        int intermediateIndex
    )
    {
        return checked(
            (ulong)configuration.ModelWidth
            + checked(
                (ulong)blockNumber * checked((ulong)configuration.ModelWidth + (ulong)configuration.IntermediateWidth)
            )
            + (ulong)configuration.ModelWidth
            + (ulong)intermediateIndex
        );
    }

    internal static bool EqualBits(IReadOnlyList<int> left, IReadOnlyList<int> right)
    {
        if (left.Count != right.Count)
        {
            return false;
        }

        for (int index = 0; index < left.Count; index++)
        {
            if (left[index] != right[index])
            {
                return false;
            }
        }

        return true;
    }

    internal static bool EqualBytes(IReadOnlyList<byte> left, IReadOnlyList<byte> right)
    {
        if (left.Count != right.Count)
        {
            return false;
        }

        for (int index = 0; index < left.Count; index++)
        {
            if (left[index] != right[index])
            {
                return false;
            }
        }

        return true;
    }

    internal static bool EqualDimensions(IReadOnlyList<ulong> actual, TensorShape expected)
    {
        if (actual.Count != expected.Rank)
        {
            return false;
        }

        for (int index = 0; index < actual.Count; index++)
        {
            if (actual[index] != expected[index])
            {
                return false;
            }
        }

        return true;
    }

    internal static void RequireBinary32Payload(
        CompletedResetBinary32Payload payload,
        int expectedElementCount,
        string role,
        CompletedResetValidationRule rule
    )
    {
        if (
            payload.Bits.Count != expectedElementCount
            || !string.Equals(HashBinary32(payload.Bits), payload.Sha256, StringComparison.Ordinal)
        )
        {
            throw Failure(rule, $"The {role} binary32 fields and canonical payload digest disagree.");
        }
    }

    internal static void RequireBytePayload(
        CompletedResetBytePayload payload,
        int expectedElementCount,
        string role,
        CompletedResetValidationRule rule
    )
    {
        if (
            payload.Bytes.Count != expectedElementCount
            || !string.Equals(HashBytes(payload.Bytes), payload.Sha256, StringComparison.Ordinal)
        )
        {
            throw Failure(rule, $"The {role} byte fields and canonical payload digest disagree.");
        }
    }

    internal static void RequireCanonicalPayloadDigest(
        IReadOnlyList<byte> payload,
        string expectedSha256,
        string role,
        CompletedResetValidationRule rule
    )
    {
        if (!string.Equals(HashBytes(payload), expectedSha256, StringComparison.Ordinal))
        {
            throw Failure(rule, $"The {role} canonical bytes and payload digest disagree.");
        }
    }

    internal static string HashBinary32(IReadOnlyList<int> bits)
    {
        ArgumentNullException.ThrowIfNull(bits);
        using IncrementalHash hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        AppendBinary32(hash, bits);

        return Convert.ToHexStringLower(hash.GetHashAndReset());
    }

    internal static string HashResetSlice(ParameterName parameterName, IReadOnlyList<int> bits)
    {
        ArgumentNullException.ThrowIfNull(parameterName);
        ArgumentNullException.ThrowIfNull(bits);
        using IncrementalHash hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        hash.AppendData(Encoding.UTF8.GetBytes(ResetSliceDigestDomain));
        hash.AppendData(Encoding.UTF8.GetBytes(parameterName.CanonicalName));
        hash.AppendData("\0fp32\0"u8);
        hash.AppendData(Encoding.ASCII.GetBytes(bits.Count.ToString(CultureInfo.InvariantCulture)));
        hash.AppendData("\0"u8);
        AppendBinary32(hash, bits);
        return Convert.ToHexStringLower(hash.GetHashAndReset());
    }

    internal static string HashBytes(IReadOnlyList<byte> bytes)
    {
        ArgumentNullException.ThrowIfNull(bytes);
        using IncrementalHash hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        Span<byte> buffer = stackalloc byte[HashBufferByteCount];
        int sourceIndex = 0;
        while (sourceIndex < bytes.Count)
        {
            int count = Math.Min(buffer.Length, bytes.Count - sourceIndex);
            for (int bufferIndex = 0; bufferIndex < count; bufferIndex++)
            {
                buffer[bufferIndex] = bytes[sourceIndex + bufferIndex];
            }

            hash.AppendData(buffer[..count]);
            sourceIndex += count;
        }

        return Convert.ToHexStringLower(hash.GetHashAndReset());
    }

    internal static DiagnosticException Failure(CompletedResetValidationRule rule, string message)
    {
        return new DiagnosticException(rule, message);
    }

    private static void AppendBinary32(IncrementalHash hash, IReadOnlyList<int> bits)
    {
        Span<byte> buffer = stackalloc byte[HashBufferByteCount];
        int sourceIndex = 0;
        while (sourceIndex < bits.Count)
        {
            int laneCount = Math.Min(buffer.Length / sizeof(int), bits.Count - sourceIndex);
            for (int laneIndex = 0; laneIndex < laneCount; laneIndex++)
            {
                BinaryPrimitives.WriteInt32LittleEndian(
                    buffer.Slice(laneIndex * sizeof(int), sizeof(int)),
                    bits[sourceIndex + laneIndex]
                );
            }

            hash.AppendData(buffer[..checked(laneCount * sizeof(int))]);
            sourceIndex += laneCount;
        }
    }
}
