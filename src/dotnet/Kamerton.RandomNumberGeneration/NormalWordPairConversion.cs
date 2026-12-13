using System;

namespace Kamerton.RandomNumberGeneration;

/// <summary>Family-shared pure conversion of one PRNG-001 word pair to a normal candidate.</summary>
internal static class NormalWordPairConversion
{
    internal static float? Convert(uint firstWord, uint secondWord, INormalMath normalMath)
    {
        ArgumentNullException.ThrowIfNull(normalMath);
        if (!NormalPolarConversion.TryPrepare(firstWord, secondWord, out NormalPolarCandidate candidate))
        {
            return null;
        }

        float logRadius = normalMath.Log32(candidate.RadiusSquared);
        float numerator = -2.0F * logRadius;
        float quotient = normalMath.Divide32(numerator, candidate.RadiusSquared);
        float multiplier = normalMath.SquareRoot32(quotient);
        return NormalPolarConversion.Complete(candidate, multiplier);
    }
}
