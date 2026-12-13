using System;

namespace Kamerton.Contracts.V1.Configuration;

/// <summary>Immutable GRAPH-001 parameter-name value.</summary>
public sealed record class ParameterName
{
    /// <summary>Creates a parameter name after validating the closed graph grammar.</summary>
    public ParameterName(string canonicalName)
    {
        ArgumentNullException.ThrowIfNull(canonicalName);
        if (!IsGraphParameterName(canonicalName))
        {
            throw new ModelConfigurationException(
                "canonicalName is outside the GRAPH-001 parameter-name grammar.",
                nameof(canonicalName)
            );
        }

        CanonicalName = canonicalName;
    }

    /// <summary>Gets the exact canonical parameter name.</summary>
    public string CanonicalName { get; }

    private static bool IsGraphParameterName(string canonicalName)
    {
        if (
            canonicalName
            is "input_projection.weight"
                or "final_normalization.normalization_scale"
                or "output_projection.weight"
                or "output_projection.bias"
        )
        {
            return true;
        }

        const string BlockPrefix = "blocks.";
        const int BlockDigitCount = 8;
        int separatorIndex = BlockPrefix.Length + BlockDigitCount;
        if (
            !canonicalName.StartsWith(BlockPrefix, StringComparison.Ordinal)
            || canonicalName.Length <= separatorIndex
            || canonicalName[separatorIndex] != '.'
        )
        {
            return false;
        }

        ReadOnlySpan<char> digits = canonicalName.AsSpan(BlockPrefix.Length, BlockDigitCount);
        foreach (char digit in digits)
        {
            if (digit is < '0' or > '9')
            {
                return false;
            }
        }

        ReadOnlySpan<char> suffix = canonicalName.AsSpan(separatorIndex + 1);
        return suffix.SequenceEqual("normalization_scale")
            || suffix.SequenceEqual("up_projection.weight")
            || suffix.SequenceEqual("gate_projection.weight")
            || suffix.SequenceEqual("down_projection.weight");
    }
}
