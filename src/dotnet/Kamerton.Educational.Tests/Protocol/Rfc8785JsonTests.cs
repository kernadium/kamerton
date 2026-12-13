using System;
using System.Globalization;
using System.Text;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.CanonicalJson;
using Xunit;

namespace Kamerton.Educational.Tests.Protocol;

/// <summary>Verifies RFC 8785 canonical number, object, and admitted-domain behavior.</summary>
public sealed class Rfc8785JsonTests
{
    /// <summary>Verifies RFC 8785 number serialization vectors.</summary>
    /// <param name="source">The source JSON number.</param>
    /// <param name="expected">The expected canonical number.</param>
    [Theory]
    [InlineData("333333333.33333329", "333333333.3333333", Label = "fraction-rounding")]
    [InlineData("1e30", "1e+30", Label = "positive-exponent")]
    [InlineData("4.50", "4.5", Label = "trailing-zero")]
    [InlineData("2e-3", "0.002", Label = "small-decimal")]
    [InlineData("1e-6", "0.000001", Label = "lower-decimal-boundary")]
    [InlineData("1e-7", "1e-7", Label = "lower-exponent-boundary")]
    [InlineData("1e20", "100000000000000000000", Label = "upper-decimal-boundary")]
    [InlineData("1e21", "1e+21", Label = "upper-exponent-boundary")]
    [InlineData("-0.0", "0", Label = "negative-zero")]
    [InlineData("5e-324", "5e-324", Label = "minimum-positive-subnormal")]
    [InlineData("2.9802322387695312e-8", "2.9802322387695312e-8", Label = "power-of-two-rounding-boundary")]
    [InlineData("2.980232238769531e-8", "2.980232238769531e-8", Label = "binade-predecessor")]
    [InlineData("2.980232238769532e-8", "2.980232238769532e-8", Label = "binade-successor")]
    [InlineData("5.960464477539062e-8", "5.960464477539062e-8", Label = "neighboring-binade-predecessor")]
    [InlineData("5.960464477539063e-8", "5.960464477539063e-8", Label = "neighboring-binade-boundary")]
    [InlineData("5.960464477539064e-8", "5.960464477539064e-8", Label = "neighboring-binade-successor")]
    [InlineData("-5e-324", "-5e-324", Label = "minimum-negative-subnormal")]
    [InlineData("1.7976931348623157e+308", "1.7976931348623157e+308", Label = "maximum-finite")]
    [InlineData("9007199254740992.0", "9007199254740992", Label = "safe-integer-boundary")]
    [InlineData("2.9514790517935283e+20", "295147905179352830000", Label = "large-integer-decimal")]
    [InlineData("9.999999999999997e-7", "9.999999999999997e-7", Label = "below-decimal-boundary")]
    [InlineData("-3.3333333333333333e-6", "-0.0000033333333333333333", Label = "small-negative-decimal")]
    public void ShouldCanonicalizeRfc8785NumberWhenLexemeIsValid(string source, string expected)
    {
        // Given: A valid JSON number lexeme encoded as UTF-8
        byte[] bytes = Encoding.UTF8.GetBytes(source);

        // When: The protocol canonicalizer serializes the number
        string canonical = Encoding.UTF8.GetString(ProtocolJson.Canonicalize(bytes));

        // Then: The canonical number matches the RFC 8785 vector
        Assert.Equal(expected, canonical);
    }

    /// <summary>Verifies property ordering and Unicode string serialization.</summary>
    [Fact]
    public void ShouldCanonicalizeObjectOrderAndUnicodeEscapesWhenPayloadIsValid()
    {
        // Given: An object with unsorted properties and a Unicode string
        byte[] bytes = Encoding.UTF8.GetBytes("{\"z\":1,\"a\":\"€\\n\",\"array\":[true,null]}");

        // When: The protocol canonicalizer serializes the object
        string canonical = Encoding.UTF8.GetString(ProtocolJson.Canonicalize(bytes));

        // Then: Properties and string escapes use canonical JSON form
        Assert.Equal("{\"a\":\"€\\n\",\"array\":[true,null],\"z\":1}", canonical);
    }

    /// <summary>Verifies rejection of integral JSON values outside admitted domains.</summary>
    /// <param name="source">The inadmissible integral lexeme.</param>
    [Theory]
    [InlineData("9007199254740992", Label = "unsafe-json-integer")]
    [InlineData("99999999999999999999999999999999999999", Label = "beyond-int64-domain")]
    public void ShouldRejectIntegerWhenValueExceedsAdmittedDomain(string source)
    {
        // Given: An integral lexeme outside the admitted JSON domain
        byte[] bytes = Encoding.UTF8.GetBytes(source);

        // When: The protocol canonicalizer parses the integral value
        void Act()
        {
            ProtocolJson.Canonicalize(bytes);
        }

        // Then: Canonicalization rejects the inadmissible integer
        Assert.Throws<JsonException>(Act);
    }

    /// <summary>Checks binary64 admission before rendering the exact retained store quantum.</summary>
    [Fact]
    public void ShouldPreserveBinary64ValueWhenRetainedQuantumIsParsed()
    {
        // Given: the exact retained fp32 half-ULP quantum at its binary64 binade boundary
        const string Quantum = "2.9802322387695312e-8";

        // When: the shared number parser admits its binary64 value
        double value = double.Parse(Quantum, CultureInfo.InvariantCulture);

        // Then: parsing has not moved it to the predecessor before canonical serialization
        Assert.Equal(0x3e60000000000000UL, BitConverter.DoubleToUInt64Bits(value));
        string rendered = Encoding.UTF8.GetString(ProtocolJson.Canonicalize(Encoding.UTF8.GetBytes(Quantum)));
        Assert.Equal(Quantum, rendered);
        Assert.Equal(
            BitConverter.DoubleToUInt64Bits(value),
            BitConverter.DoubleToUInt64Bits(double.Parse(rendered, CultureInfo.InvariantCulture))
        );
    }

    /// <summary>
    /// Protects shortest decimal rendering on both independently observed binade failures and their neighbors.
    /// </summary>
    /// <param name="bits">The exact binary64 source bits.</param>
    /// <param name="expected">The shortest nearest-even ECMAScript rendering.</param>
    [Theory]
    [InlineData(0x3e5fffffffffffffUL, "2.980232238769531e-8", Label = "minus25-predecessor")]
    [InlineData(0x3e60000000000000UL, "2.9802322387695312e-8", Label = "minus25-boundary")]
    [InlineData(0x3e60000000000001UL, "2.980232238769532e-8", Label = "minus25-successor")]
    [InlineData(0x040fffffffffffffUL, "4.104536801298376e-289", Label = "minus958-predecessor")]
    [InlineData(0x0410000000000000UL, "4.1045368012983762e-289", Label = "minus958-boundary")]
    [InlineData(0x0410000000000001UL, "4.104536801298377e-289", Label = "minus958-successor")]
    public void ShouldRenderShortestDecimalWhenExactBitsNeighborObservedBinadeDefect(ulong bits, string expected)
    {
        // Given: exact source bits, independent of decimal input parsing or the SDK's round-trip formatter
        double value = BitConverter.UInt64BitsToDouble(bits);

        // When: the common production formatter selects the shortest admitted decimal
        string observed = CanonicalBinary64.FormatPositive(value);

        // Then: the selected bytes and their binary64 round trip are both exact
        Assert.Equal(expected, observed);
        Assert.Equal(bits, BitConverter.DoubleToUInt64Bits(double.Parse(observed, CultureInfo.InvariantCulture)));
    }

    /// <summary>The starting precision only shortens the exact search; it never changes the rendered decimal.</summary>
    /// <param name="bits">The exact binary64 source bits.</param>
    /// <param name="precisionHint">A starting precision that is shorter or longer than the shortest one.</param>
    /// <param name="expected">The shortest nearest-even ECMAScript rendering.</param>
    [Theory]
    [InlineData(0x3e5fffffffffffffUL, 1, "2.980232238769531e-8", Label = "too-short-hint")]
    [InlineData(0x3e5fffffffffffffUL, 17, "2.980232238769531e-8", Label = "too-long-hint")]
    [InlineData(0x3e60000000000000UL, 16, "2.9802322387695312e-8", Label = "one-short-hint")]
    [InlineData(0x0410000000000001UL, 0, "4.104536801298377e-289", Label = "out-of-range-hint")]
    [InlineData(0x3ff0000000000000UL, 17, "1", Label = "one-digit-value-long-hint")]
    public void ShouldRenderShortestDecimalWhenPrecisionHintIsWrong(ulong bits, int precisionHint, string expected)
    {
        // Given: exact source bits and a starting precision that is not the shortest digit count
        double value = BitConverter.UInt64BitsToDouble(bits);

        // When: the exact search starts from that precision
        string observed = CanonicalBinary64.FormatPositive(value, precisionHint);

        // Then: the result is the same shortest decimal the search finds from any start
        Assert.Equal(expected, observed);
        Assert.Equal(CanonicalBinary64.FormatPositive(value), observed);
    }

    /// <summary>Admits finite artifact numbers without relaxing the request integer domain.</summary>
    /// <param name="source">The retained wide integral binary64 lexeme.</param>
    /// <param name="expected">Its exact canonical rendering.</param>
    [Theory]
    [InlineData("9007199254740992", "9007199254740992", Label = "binary64-integral-boundary")]
    [InlineData("295147905179352830000", "295147905179352830000", Label = "retained-wide-binary64")]
    public void ShouldCanonicalizeWideNumberWhenArtifactDomainIsExplicit(string source, string expected)
    {
        // Given: a finite binary64 artifact number outside request integer admission
        byte[] bytes = Encoding.UTF8.GetBytes(source);

        // When: the explicit artifact entry point uses the shared canonical number formatter
        string actual = Encoding.UTF8.GetString(ProtocolJson.CanonicalizeNumericalArtifact(bytes));

        // Then: retained numerical bytes render exactly, while ordinary requests still reject them
        Assert.Equal(expected, actual);
        Assert.Throws<JsonException>(() => ProtocolJson.Canonicalize(bytes));
    }

    /// <summary>Rejects nonfinite and unsupported numerical-artifact forms before identity admission.</summary>
    /// <param name="source">A nonfinite or unsupported JSON numeric form.</param>
    [Theory]
    [InlineData("1e999", Label = "nonfinite")]
    [InlineData("NaN", Label = "unsupported-nan")]
    [InlineData("Infinity", Label = "unsupported-infinity")]
    [InlineData("{\"a\":1,\"a\":2}", Label = "duplicate-artifact-field")]
    [InlineData("\ufeff0", Label = "artifact-bom")]
    public void ShouldRejectNumberWhenArtifactFormIsUnsupported(string source)
    {
        // Given: a numerical artifact with no finite binary64 representation
        byte[] bytes = Encoding.UTF8.GetBytes(source);

        // When: explicit artifact admission attempts to authenticate the unsupported number.
        Exception? error = Record.Exception(() => ProtocolJson.CanonicalizeNumericalArtifact(bytes));

        // Then: it refuses instead of normalizing the input to a retained identity.
        Assert.IsAssignableFrom<JsonException>(error);
    }
}
