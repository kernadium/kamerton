using System;
using System.Buffers.Binary;
using System.Collections.Generic;

namespace Kamerton.SnapshotArtifacts.Selftest;

/// <summary>One family-owned packed-word encoding; callers supply their admitted primitive execution.</summary>
internal static class SelftestCommonOutputs
{
    internal static byte[] Scalar(
        IReadOnlyList<ScalarSelftestVector> vectors,
        Func<double, ushort> convertBFloat16,
        Func<double, uint> convertBinary32
    )
    {
        RequireNonempty(vectors.Count);
        int byteCount = 0;
        foreach (ScalarSelftestVector vector in vectors)
        {
            // The retained destination words have exactly the IEEE bf16/fp32 widths.
            byteCount = checked(byteCount + (vector.IsBFloat16 ? sizeof(ushort) : sizeof(uint)));
        }
        byte[] output = new byte[byteCount];
        int offset = 0;
        foreach (ScalarSelftestVector vector in vectors)
        {
            double source = BitConverter.UInt64BitsToDouble(vector.SourceBits);
            if (vector.IsBFloat16)
            {
                BinaryPrimitives.WriteUInt16LittleEndian(output.AsSpan(offset), convertBFloat16(source));
                offset += sizeof(ushort);
            }
            else
            {
                BinaryPrimitives.WriteUInt32LittleEndian(output.AsSpan(offset), convertBinary32(source));
                offset += sizeof(uint);
            }
        }
        return output;
    }

    internal static byte[] Permutation(
        IReadOnlyList<PermutationSelftestVector> vectors,
        Func<PermutationSelftestVector, uint[]> execute
    )
    {
        RequireNonempty(vectors.Count);
        const int LaneCount = 4; // PRNG-001 Philox4x32 output width.
        byte[] output = new byte[checked(vectors.Count * LaneCount * sizeof(uint))];
        for (int vectorIndex = 0; vectorIndex < vectors.Count; vectorIndex++)
        {
            uint[] words = execute(vectors[vectorIndex]);
            if (words.Length != LaneCount)
            {
                throw new ArgumentException("The admitted permutation must return exactly four words.");
            }
            for (int lane = 0; lane < LaneCount; lane++)
            {
                BinaryPrimitives.WriteUInt32LittleEndian(
                    output.AsSpan((vectorIndex * LaneCount + lane) * sizeof(uint)),
                    words[lane]
                );
            }
        }
        return output;
    }

    internal static byte[] Normal(
        IReadOnlyList<NormalSelftestVector> vectors,
        Func<NormalSelftestVector, float?> execute
    )
    {
        RequireNonempty(vectors.Count);
        byte[] output = new byte[checked(vectors.Count * sizeof(uint))];
        for (int vectorIndex = 0; vectorIndex < vectors.Count; vectorIndex++)
        {
            float? normal = execute(vectors[vectorIndex]);
            if (normal is null)
            {
                // A rejected retained pair is a row mismatch: retain only actually emitted words.
                return output.AsSpan(0, vectorIndex * sizeof(uint)).ToArray();
            }
            BinaryPrimitives.WriteUInt32LittleEndian(
                output.AsSpan(vectorIndex * sizeof(uint)),
                BitConverter.SingleToUInt32Bits(normal.Value)
            );
        }
        return output;
    }

    private static void RequireNonempty(int count)
    {
        if (count == 0)
        {
            throw new ArgumentException("Selftest cannot execute an empty common vector inventory.");
        }
    }
}
