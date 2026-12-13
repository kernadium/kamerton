using System;
using System.Globalization;
using System.Numerics;

namespace Kamerton.Contracts.V1.CanonicalJson;

/// <summary>
/// Shortest nearest decimal within the exact binary64 rounding interval; ties select an even significand.
/// </summary>
internal static class CanonicalBinary64
{
    internal static string Format(double value)
    {
        _ = double.IsFinite(value)
            ? true
            : throw new ArgumentException("Canonical JSON numbers must be finite binary64 values.", nameof(value));
        return value == 0 ? "0" : (value < 0 ? "-" : string.Empty) + FormatPositive(Math.Abs(value));
    }

    internal static string FormatPositive(double value)
    {
        return FormatPositive(value, RoundTripDigitCount(value));
    }

    /// <summary>
    /// Renders from an exact search that starts at <paramref name="precisionHint"/> significant digits.
    /// Any hint gives the same result; a hint close to the shortest digit count only saves time.
    /// </summary>
    internal static string FormatPositive(double value, int precisionHint)
    {
        BinaryRational exact = BinaryRational.From(value);
        BinaryRational lower = BinaryRational.Midpoint(BinaryRational.From(Math.BitDecrement(value)), exact);
        BinaryRational successor =
            value == double.MaxValue
                ? new(BigInteger.One << 1024, BigInteger.One)
                : BinaryRational.From(Math.BitIncrement(value));
        BinaryRational upper = BinaryRational.Midpoint(exact, successor);
        bool inclusive = (BitConverter.DoubleToUInt64Bits(value) & 1) == 0;
        int magnitude = DecimalMagnitude(value, exact);
        ShortestDecimalSearch search = new(exact, lower, upper, inclusive, magnitude);
        // Admission only grows with precision: if a p-digit decimal is admitted, then at p+1 digits the
        // floor or ceiling of the scaled exact value lies between that decimal and the exact value, inside
        // the rounding interval, and is admitted too. So when the precision below the hint admits nothing,
        // no smaller precision does, and scanning upward from the hint finds the same first admitted
        // precision as scanning from one digit. If it does admit, the scan starts at one digit. The exact
        // search alone decides the digits; the hint only skips precisions that cannot admit.
        int hint = Math.Clamp(precisionHint, 1, 17);
        int firstPrecision = hint > 1 && search.TryRender(hint - 1) is not null ? 1 : hint;
        for (int precision = firstPrecision; precision <= 17; precision++)
        {
            if (search.TryRender(precision) is string rendered)
            {
                return rendered;
            }
        }
        throw new InvalidOperationException(
            "Finite binary64 has no admitted shortest decimal within seventeen digits."
        );
    }

    /// <summary>
    /// Significant digits in the runtime's shortest round-trip rendering. Used only as the starting
    /// precision of the exact search, never as the result; a wrong hint costs time, not bytes.
    /// </summary>
    private static int RoundTripDigitCount(double value)
    {
        string text = value.ToString("R", CultureInfo.InvariantCulture);
        int exponentIndex = text.IndexOfAny(['E', 'e']);
        string mantissa = exponentIndex < 0 ? text : text[..exponentIndex];
        return mantissa.Replace(".", string.Empty, StringComparison.Ordinal).Trim('0').Length;
    }

    /// <summary>The exact value, its binary64 rounding interval and its decimal magnitude.</summary>
    private readonly record struct ShortestDecimalSearch(
        BinaryRational Exact,
        BinaryRational Lower,
        BinaryRational Upper,
        bool Inclusive,
        int Magnitude
    )
    {
        /// <summary>
        /// The nearest admitted decimal with this many significant digits, or null when none is admitted.
        /// </summary>
        internal string? TryRender(int precision)
        {
            int exponent = Magnitude - precision + 1;
            BinaryRational scaled = Exact.ScaleDecimal(-exponent);
            BigInteger floor = BigInteger.DivRem(scaled.Numerator, scaled.Denominator, out BigInteger remainder);
            bool floorAdmitted = Admitted(floor, exponent, Lower, Upper, Inclusive);
            bool ceilingAdmitted = Admitted(floor + 1, exponent, Lower, Upper, Inclusive);
            if (!floorAdmitted && !ceilingAdmitted)
            {
                return null;
            }
            bool chooseCeiling =
                !floorAdmitted
                || ceilingAdmitted
                    && (2 * remainder > scaled.Denominator || 2 * remainder == scaled.Denominator && !floor.IsEven);
            return Render(chooseCeiling ? floor + 1 : floor, exponent);
        }
    }

    private static int DecimalMagnitude(double value, BinaryRational exact)
    {
        int exponent = (int)Math.Floor(Math.Log10(value));
        while (exact.CompareTo(BinaryRational.Decimal(BigInteger.One, exponent)) < 0)
        {
            exponent--;
        }
        while (exact.CompareTo(BinaryRational.Decimal(BigInteger.One, exponent + 1)) >= 0)
        {
            exponent++;
        }
        return exponent;
    }

    private static bool Admitted(
        BigInteger significand,
        int exponent,
        BinaryRational lower,
        BinaryRational upper,
        bool inclusive
    )
    {
        if (significand.IsZero)
        {
            return false;
        }
        BinaryRational candidate = BinaryRational.Decimal(significand, exponent);
        int lowerOrder = candidate.CompareTo(lower);
        int upperOrder = candidate.CompareTo(upper);
        return inclusive ? lowerOrder >= 0 && upperOrder <= 0 : lowerOrder > 0 && upperOrder < 0;
    }

    private static string Render(BigInteger significand, int exponent)
    {
        while (significand % 10 == 0)
        {
            significand /= 10;
            exponent++;
        }
        string digits = significand.ToString(CultureInfo.InvariantCulture);
        int decimalPosition = digits.Length + exponent;
        if (decimalPosition is > 0 and <= 21)
        {
            return decimalPosition >= digits.Length
                ? digits + new string('0', decimalPosition - digits.Length)
                : digits.Insert(decimalPosition, ".");
        }
        if (decimalPosition is <= 0 and > -6)
        {
            return "0." + new string('0', -decimalPosition) + digits;
        }
        string mantissa = digits.Length == 1 ? digits : digits.Insert(1, ".");
        int scientificExponent = decimalPosition - 1;
        return mantissa
            + "e"
            + (scientificExponent >= 0 ? "+" : string.Empty)
            + scientificExponent.ToString(CultureInfo.InvariantCulture);
    }
}

/// <summary>Exact positive rational arithmetic used only to select the canonical decimal representation.</summary>
internal readonly record struct BinaryRational(BigInteger Numerator, BigInteger Denominator)
{
    internal static BinaryRational From(double value)
    {
        ulong bits = BitConverter.DoubleToUInt64Bits(value);
        int biasedExponent = (int)((bits >> 52) & 0x7ff);
        BigInteger significand = bits & 0x000f_ffff_ffff_ffff;
        int exponent = -1074;
        if (biasedExponent != 0)
        {
            significand += BigInteger.One << 52;
            exponent = biasedExponent - 1075;
        }
        return exponent >= 0
            ? new(significand << exponent, BigInteger.One)
            : new(significand, BigInteger.One << -exponent);
    }

    internal static BinaryRational Decimal(BigInteger significand, int exponent)
    {
        return exponent >= 0
            ? new(significand * BigInteger.Pow(10, exponent), BigInteger.One)
            : new(significand, BigInteger.Pow(10, -exponent));
    }

    internal static BinaryRational Midpoint(BinaryRational left, BinaryRational right)
    {
        return new(
            left.Numerator * right.Denominator + right.Numerator * left.Denominator,
            2 * left.Denominator * right.Denominator
        );
    }

    internal BinaryRational ScaleDecimal(int exponent)
    {
        return exponent >= 0
            ? new(Numerator * BigInteger.Pow(10, exponent), Denominator)
            : new(Numerator, Denominator * BigInteger.Pow(10, -exponent));
    }

    internal int CompareTo(BinaryRational other)
    {
        return (Numerator * other.Denominator).CompareTo(other.Numerator * Denominator);
    }
}
