using System;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.OptimizerSupport;

namespace Kamerton.Optimized.Optimizer.Q8;

/// <summary>Precomputed codebook, exact midpoint thresholds, and top-16 binary32 prefix lookup table.</summary>
internal sealed class Q8MomentLookupTable
{
    private const int PrefixBucketCount = 1 << 16;
    private const int PositiveUnitPrefix = 0x3F80;
    private const int PositiveFiniteLimitPrefix = 0x7F80;
    private const int NegativeZeroPrefix = 0x8000;
    private const int NegativeUnitPrefix = 0xBF80;
    private const uint LowBitsMask = 0xFFFFU;

    private static readonly Lazy<MomentLookupTables> Tables = new(LoadLookupTables);

    private Q8MomentLookupTable(float[] codebook, float[] thresholds, byte[] prefixLowerCodes)
    {
        Codebook = codebook;
        Thresholds = thresholds;
        PrefixLowerCodes = prefixLowerCodes;
    }

    internal float[] Codebook { get; }

    internal float[] Thresholds { get; }

    internal byte[] PrefixLowerCodes { get; }

    internal static Q8MomentLookupTable For(OptimizerMomentKind momentKind)
    {
        return momentKind switch
        {
            OptimizerMomentKind.First => Tables.Value.SignedFirstMoment,
            OptimizerMomentKind.Second => Tables.Value.UnsignedSecondMoment,
            _ => throw new OptimizerException("Moment kind is outside the closed Adam registry."),
        };
    }

    private static Q8MomentLookupTable Build(ReadOnlySpan<float> codebook)
    {
        if (codebook.Length != OptimizerQ8Codebooks.EntryCount)
        {
            throw new OptimizerException("Authenticated q8 codebook length must equal 256 entries.");
        }

        float[] thresholds = BuildThresholds(codebook);
        byte[] prefixLowerCodes = BuildPrefixLowerCodes(thresholds);
        return new Q8MomentLookupTable(codebook.ToArray(), thresholds, prefixLowerCodes);
    }

    private static MomentLookupTables LoadLookupTables()
    {
        OptimizerQ8Codebooks.EnsureAuthenticated();
        return new MomentLookupTables(
            Build(OptimizerQ8Codebooks.SignedFirstMomentTable),
            Build(OptimizerQ8Codebooks.UnsignedSecondMomentTable)
        );
    }

    private static float[] BuildThresholds(ReadOnlySpan<float> codebook)
    {
        // Threshold equivalence relies on the two pinned codebooks, whose exact double-precision
        // midpoints match exact distance selection and lower-code tie breaking on every binary32 input.
        float[] thresholds = new float[OptimizerQ8Codebooks.EntryCount];
        for (int lowerCode = 0; lowerCode < OptimizerQ8Codebooks.EntryCount - 1; lowerCode++)
        {
            float lowerValue = codebook[lowerCode];
            float higherValue = codebook[lowerCode + 1];
            if (!(lowerValue < higherValue))
            {
                throw new OptimizerException("Authenticated q8 codebook entries must be strictly increasing.");
            }

            // Store the greatest binary32 float <= the exact midpoint so `x > threshold` matches
            // `(higherValue - x) < (x - lowerValue)` and preserves the lower-code rule on every tie.
            double midpoint = 0.5 * ((double)lowerValue + higherValue);
            float threshold = (float)midpoint;
            if (threshold > midpoint)
            {
                threshold = MathF.BitDecrement(threshold);
            }

            thresholds[lowerCode] = threshold;
        }

        thresholds[OptimizerQ8Codebooks.EntryCount - 1] = float.PositiveInfinity;
        return thresholds;
    }

    private static byte[] BuildPrefixLowerCodes(float[] thresholds)
    {
        byte[] prefixLowerCodes = new byte[PrefixBucketCount];
        for (int prefix = 0; prefix < PositiveUnitPrefix; prefix++)
        {
            uint rawPrefix = (uint)prefix << 16;
            float lowValue = BitConverter.UInt32BitsToSingle(rawPrefix);
            float highValue = BitConverter.UInt32BitsToSingle(rawPrefix | LowBitsMask);
            prefixLowerCodes[prefix] = ComputeBucketLowerCode(lowValue, highValue, thresholds);
        }

        Array.Fill(
            prefixLowerCodes,
            OptimizerQ8Codebooks.UnitEndpointCode,
            PositiveUnitPrefix,
            PositiveFiniteLimitPrefix - PositiveUnitPrefix
        );
        for (int prefix = NegativeZeroPrefix; prefix < NegativeUnitPrefix; prefix++)
        {
            uint rawPrefix = (uint)prefix << 16;
            // Negative IEEE 754 binary32 values invert magnitude order: setting the low bits yields the minimum.
            float lowValue = BitConverter.UInt32BitsToSingle(rawPrefix | LowBitsMask);
            float highValue = BitConverter.UInt32BitsToSingle(rawPrefix);
            prefixLowerCodes[prefix] = ComputeBucketLowerCode(lowValue, highValue, thresholds);
        }

        return prefixLowerCodes;
    }

    private static byte ComputeBucketLowerCode(float lowValue, float highValue, float[] thresholds)
    {
        int lowCode = SearchThresholds(lowValue, thresholds);
        int highCode = SearchThresholds(highValue, thresholds);
        if (highCode - lowCode > 1)
        {
            throw new OptimizerException("Q8 prefix lookup bucket spans more than one midpoint threshold.");
        }

        return (byte)lowCode;
    }

    private static int SearchThresholds(float value, float[] thresholds)
    {
        int low = 0;
        int high = OptimizerQ8Codebooks.EntryCount - 1;
        while (low < high)
        {
            int middle = low + ((high - low) >> 1);
            if (value > thresholds[middle])
            {
                low = middle + 1;
            }
            else
            {
                high = middle;
            }
        }

        return low;
    }

    private sealed record MomentLookupTables(
        Q8MomentLookupTable SignedFirstMoment,
        Q8MomentLookupTable UnsignedSecondMoment
    );
}
