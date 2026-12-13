namespace Kamerton.RandomNumberGeneration;

/// <summary>Backend-free PRNG-001 preparation and completion for one normal word pair.</summary>
internal static class NormalPolarConversion
{
    internal static bool TryPrepare(uint firstWord, uint secondWord, out NormalPolarCandidate candidate)
    {
        float firstUniform = RandomNumberGeneration.UniformFraction(firstWord);
        float secondUniform = RandomNumberGeneration.UniformFraction(secondWord);
        float scaledFirst = 2.0F * firstUniform;
        float scaledSecond = 2.0F * secondUniform;
        float firstCoordinate = scaledFirst - 1.0F;
        float secondCoordinate = scaledSecond - 1.0F;
        float firstCoordinateSquared = firstCoordinate * firstCoordinate;
        float secondCoordinateSquared = secondCoordinate * secondCoordinate;
        float radiusSquared = firstCoordinateSquared + secondCoordinateSquared;
        if (radiusSquared is <= 0.0F or >= 1.0F)
        {
            candidate = default;
            return false;
        }

        candidate = new NormalPolarCandidate(firstCoordinate, radiusSquared);
        return true;
    }

    internal static float Complete(NormalPolarCandidate candidate, float multiplier)
    {
        return candidate.FirstCoordinate * multiplier;
    }
}

internal readonly record struct NormalPolarCandidate(float FirstCoordinate, float RadiusSquared);
