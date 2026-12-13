using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Security.Cryptography;
using System.Text.Json;

namespace Kamerton.Contracts.Semantics;

internal readonly record struct StrictMathFixtureIdentity(
    string SourcePath,
    int ByteCount,
    string Sha256,
    string SchemaVersion
);

internal readonly record struct StrictMathFiniteLogarithmKatRow(uint InputBits, uint ExpectedBits);

internal readonly record struct StrictMathDomainLogarithmKatRow(uint InputBits);

internal static class StrictMathKatFixture
{
    internal const string SourcePath = "canonical-reference/tests/fixtures/strict_math/strict-math-kats.json";

    internal const string ExpectedSchemaVersion = "kamerton.strict-math-kats.v1";

    private const string ResourceName = "Kamerton.Contracts.Fixtures.strict_math.strict-math-kats.json";

    // Contract: the authenticated fixture contains twelve admitted log32 rows and seven rows
    // outside the positive-finite sampler domain. Changing either denominator changes the battery.
    private const int ExpectedFiniteLogarithmRowCount = 12;
    private const int ExpectedDomainLogarithmRowCount = 7;
    private const uint Binary32MagnitudeMask = 0x7FFF_FFFFU;
    private const uint Binary32ExponentMask = 0x7F80_0000U;
    private const uint Binary32SignMask = 0x8000_0000U;

    private static readonly Lazy<LoadedStrictMathFixture> LoadedFixture = new(LoadAuthenticatedFixture);

    internal static StrictMathFixtureIdentity Identity => LoadedFixture.Value.Identity;

    internal static ReadOnlySpan<StrictMathFiniteLogarithmKatRow> FiniteLogarithmRows =>
        LoadedFixture.Value.FiniteLogarithmRows;

    internal static ReadOnlySpan<StrictMathDomainLogarithmKatRow> DomainLogarithmRows =>
        LoadedFixture.Value.DomainLogarithmRows;

    private static LoadedStrictMathFixture LoadAuthenticatedFixture()
    {
        byte[] payload = ReadEmbeddedPayload();
        string observedSha256 = Convert.ToHexStringLower(SHA256.HashData(payload));
        using JsonDocument document = JsonDocument.Parse(payload);
        JsonElement root = document.RootElement;
        string schemaVersion = RequiredString(root, "schema_version");
        if (!string.Equals(schemaVersion, ExpectedSchemaVersion, StringComparison.Ordinal))
        {
            throw new InvalidDataException($"Embedded {SourcePath} has an unexpected schema version.");
        }

        (StrictMathFiniteLogarithmKatRow[] finiteRows, StrictMathDomainLogarithmKatRow[] domainRows) =
            ParseLogarithmRows(root);
        StrictMathFixtureIdentity identity = new(SourcePath, payload.Length, observedSha256, schemaVersion);
        return new LoadedStrictMathFixture(identity, finiteRows, domainRows);
    }

    private static byte[] ReadEmbeddedPayload()
    {
        using Stream payloadStream = typeof(StrictMathKatFixture).Assembly.GetManifestResourceStream(ResourceName)
            ?? throw new InvalidDataException($"Embedded strict-math fixture resource {ResourceName} is absent.");
        byte[] payload = new byte[checked((int)payloadStream.Length)];
        payloadStream.ReadExactly(payload);
        return payload;
    }

    private static (
        StrictMathFiniteLogarithmKatRow[] FiniteRows,
        StrictMathDomainLogarithmKatRow[] DomainRows
    ) ParseLogarithmRows(JsonElement root)
    {
        JsonElement logarithmRows = root.GetProperty("operations").GetProperty("log32");
        List<StrictMathFiniteLogarithmKatRow> finiteRows = [with(ExpectedFiniteLogarithmRowCount)];
        List<StrictMathDomainLogarithmKatRow> domainRows = [with(ExpectedDomainLogarithmRowCount)];
        foreach (JsonElement row in logarithmRows.EnumerateArray())
        {
            uint inputBits = ParseBinary32Bits(row, "input_bits");
            JsonElement expected = row.GetProperty("expected");
            bool hasExpectedBits = expected.TryGetProperty("bits", out JsonElement expectedBits);
            if (IsPositiveFinite(inputBits))
            {
                if (!hasExpectedBits)
                {
                    throw new InvalidDataException("A positive-finite strict-math logarithm row has no expected bits.");
                }

                finiteRows.Add(new StrictMathFiniteLogarithmKatRow(inputBits, ParseBinary32Bits(expectedBits)));
            }
            else
            {
                if (hasExpectedBits)
                {
                    throw new InvalidDataException(
                        "A strict-math logarithm domain row unexpectedly contains finite bits."
                    );
                }

                domainRows.Add(new StrictMathDomainLogarithmKatRow(inputBits));
            }
        }

        _ =
            finiteRows.Count == ExpectedFiniteLogarithmRowCount && domainRows.Count == ExpectedDomainLogarithmRowCount
                ? true
                : throw new InvalidDataException("Embedded strict-math logarithm row denominators are incomplete.");

        return ([.. finiteRows], [.. domainRows]);
    }

    private static uint ParseBinary32Bits(JsonElement owner, string propertyName)
    {
        return ParseBinary32Bits(owner.GetProperty(propertyName));
    }

    private static uint ParseBinary32Bits(JsonElement element)
    {
        string bits = element.GetString()
            ?? throw new InvalidDataException("A strict-math binary32 bit string is null.");
        return uint.Parse(bits, NumberStyles.AllowHexSpecifier, CultureInfo.InvariantCulture);
    }

    private static string RequiredString(JsonElement owner, string propertyName)
    {
        return owner.GetProperty(propertyName).GetString()
            ?? throw new InvalidDataException($"Strict-math fixture property {propertyName} is null.");
    }

    private static bool IsPositiveFinite(uint bits)
    {
        return (bits & Binary32SignMask) == 0U
            && (bits & Binary32MagnitudeMask) != 0U
            && (bits & Binary32ExponentMask) != Binary32ExponentMask;
    }

    private sealed record LoadedStrictMathFixture(
        StrictMathFixtureIdentity Identity,
        StrictMathFiniteLogarithmKatRow[] FiniteLogarithmRows,
        StrictMathDomainLogarithmKatRow[] DomainLogarithmRows
    );
}
