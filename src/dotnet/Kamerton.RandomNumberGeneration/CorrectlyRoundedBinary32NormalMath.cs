using System;

namespace Kamerton.RandomNumberGeneration;

internal sealed class CorrectlyRoundedBinary32NormalMath : INormalMath
{
    private CorrectlyRoundedBinary32NormalMath(string strictScalarBatteryRevision)
    {
        StrictScalarBatteryRevision = strictScalarBatteryRevision;
    }

    private string StrictScalarBatteryRevision { get; }

    public string Identity =>
        string.Join(
            '_',
            "core_math_logf",
            CoreMathBinary32Logarithm.UpstreamRevision,
            CoreMathBinary32Logarithm.UpstreamSourceSha256,
            CoreMathBinary32Logarithm.PortRevision,
            StrictScalarBatteryRevision
        );

    internal static CorrectlyRoundedBinary32NormalMath Create(string strictScalarBatteryRevision)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(strictScalarBatteryRevision);
        return new CorrectlyRoundedBinary32NormalMath(strictScalarBatteryRevision);
    }

    public float Log32(float value)
    {
        RequirePositiveFinite(value, nameof(value));
        return CoreMathBinary32Logarithm.Log(value);
    }

    public float Divide32(float numerator, float denominator)
    {
        RequireFinite(numerator, nameof(numerator));
        RequireFinite(denominator, nameof(denominator));
        return (BitConverter.SingleToUInt32Bits(denominator) & 0x7FFF_FFFFU) == 0U
            ? throw new RandomInputException("Binary32 normal-math denominator must be nonzero.", nameof(denominator))
            : numerator / denominator;
    }

    public float SquareRoot32(float value)
    {
        RequireFinite(value, nameof(value));
        uint bits = BitConverter.SingleToUInt32Bits(value);
        return (bits & 0x8000_0000U) != 0U && (bits & 0x7FFF_FFFFU) != 0U
            ? throw new RandomInputException(
                "Binary32 normal-math square-root value must be nonnegative.",
                nameof(value)
            )
            : MathF.Sqrt(value);
    }

    private static void RequirePositiveFinite(float value, string parameterName)
    {
        RequireFinite(value, parameterName);
        uint bits = BitConverter.SingleToUInt32Bits(value);
        if ((bits & 0x8000_0000U) != 0U || (bits & 0x7FFF_FFFFU) == 0U)
        {
            throw new RandomInputException("Binary32 normal-math logarithm value must be positive.", parameterName);
        }
    }

    private static void RequireFinite(float value, string parameterName)
    {
        if (!float.IsFinite(value))
        {
            throw new RandomInputException("Binary32 normal-math value must be finite.", parameterName);
        }
    }
}
