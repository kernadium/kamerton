using System;
using System.IO;
using System.Linq;
using System.Security.Cryptography;
using System.Text.Json;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.DataTypes;
using Kamerton.Educational.DataType;
using Xunit;

namespace Kamerton.Educational.Tests.ScalarConversions;

/// <summary>Verifies both direct-RNE routes against the authenticated shared conversion asset.</summary>
public sealed class WhenScalarConversionRoutesExecute
{
    private static readonly JsonSerializerOptions IndentedOptions = new() { WriteIndented = true };

    /// <summary>Verifies production bytes carry the exact retained root and generation identity.</summary>
    [Fact]
    public void ShouldAuthenticateEmbeddedAssetWhenProductionFixtureLoads()
    {
        // Given: the embedded conversion-asset resource name
        const string ResourceName = "Kamerton.Educational.Fixtures.conversion_kat.scalar-conversion-kat.v1.json";

        // When: the asset identity and assembly resource names are loaded
        ScalarConversionKatIdentity identity = ScalarConversionKatFixture.Identity;
        string[] resourceNames = typeof(ScalarConversionKatFixture).Assembly.GetManifestResourceNames();

        // Then: the exact retained identity and embedded resource are exposed
        Assert.Equal("spec/assets/conversion-kat/scalar-conversion-kat.v1.json", identity.SourcePath);
        using Stream payloadStream = typeof(ScalarConversionKatFixture).Assembly.GetManifestResourceStream(ResourceName)
            ?? throw new InvalidDataException("The scalar-conversion resource is missing.");
        using MemoryStream payload = new();
        payloadStream.CopyTo(payload);
        Assert.Equal(payload.Length, identity.ByteCount);
        Assert.Equal(Convert.ToHexStringLower(SHA256.HashData(payload.ToArray())), identity.Sha256);
        Assert.Equal("kamerton.scalar-conversion-kat/v1", identity.Schema);
        Assert.Equal("kamerton:scalar_conversion_kat:1.0", identity.ContractId);
        Assert.Equal("scalar_conversion_direct_rne_v1", identity.AssetId);
        Assert.Equal("v1", identity.GoldenStatus);
        AssertGenerationIdentity(identity.GenerationIdentity, ResourceName);
        Assert.Contains(ResourceName, resourceNames);
    }

    /// <summary>Verifies route metadata, closed denominators, and the divergent path identity.</summary>
    [Fact]
    public void ShouldExposeOnlyRetainedRoutesWhenProductionFixtureLoads()
    {
        // Given: the closed expected route and witness row counts
        const int ExpectedBinary32Rows = 15;
        const int ExpectedBFloat16Rows = 14;
        const int ExpectedWitnessRows = 3;

        // When: the route and double-rounding witness identities are loaded
        ScalarConversionKatRouteIdentity binary32 = ScalarConversionKatFixture.Binary32RouteIdentity;
        ScalarConversionKatRouteIdentity bfloat16 = ScalarConversionKatFixture.BFloat16RouteIdentity;
        ScalarConversionKatWitnessIdentity witnesses = ScalarConversionKatFixture.DoubleRoundingWitnessIdentity;

        // Then: only the exact retained identities and denominators are exposed
        AssertRouteIdentity(binary32, ScalarConversionKatFixture.ExpectedBinary32RouteId, "fp32", ExpectedBinary32Rows);
        AssertRouteIdentity(bfloat16, ScalarConversionKatFixture.ExpectedBFloat16RouteId, "bf16", ExpectedBFloat16Rows);
        Assert.Equal(ExpectedBinary32Rows, ScalarConversionKatFixture.Binary32Rows.Length);
        Assert.Equal(ExpectedBFloat16Rows, ScalarConversionKatFixture.BFloat16Rows.Length);
        Assert.Equal(ScalarConversionKatFixture.ExpectedBFloat16RouteId, witnesses.RouteId);
        Assert.Equal("fp64", witnesses.SourceDType);
        Assert.Equal("fp32", witnesses.IntermediateDType);
        Assert.Equal("bf16", witnesses.DestinationDType);
        Assert.Equal(ExpectedWitnessRows, witnesses.WitnessCount);
        Assert.Equal(ExpectedWitnessRows, ScalarConversionKatFixture.DoubleRoundingRows.Length);
    }

    /// <summary>Malformed JSON cannot produce a partial known-answer fixture.</summary>
    [Fact]
    public void ShouldRejectPayloadWhenItsJsonIsMalformed()
    {
        // Given: bytes that are not a JSON document.
        byte[] invalid = [0, 0, 0];
        // When: the scalar-conversion parser authenticates the malformed payload.
        // Then: ingress refuses without returning any numerical rows.
        Assert.Throws<InvalidDataException>(() => ScalarConversionKatParser.Authenticate(invalid));
    }

    /// <summary>Equivalent source formatting changes identities without changing numerical rows.</summary>
    [Fact]
    public void ShouldReportActualSectionIdentitiesWhenEquivalentFixtureFormattingChanges()
    {
        // Given: the same authored KAT values with harmless JSON formatting changed.
        using Stream stream = typeof(ScalarConversionKatFixture).Assembly.GetManifestResourceStream(
            "Kamerton.Educational.Fixtures.conversion_kat.scalar-conversion-kat.v1.json"
        ) ?? throw new InvalidDataException("The scalar-conversion resource is missing.");
        using JsonDocument original = JsonDocument.Parse(stream);
        byte[] bytes = JsonSerializer.SerializeToUtf8Bytes(original.RootElement, IndentedOptions);
        // When: current payloads are parsed without a compiled section fingerprint.
        AuthenticatedScalarConversionKat parsed = ScalarConversionKatParser.Authenticate(bytes);
        // Then: runtime identities describe those bytes and every numerical row is unchanged.
        Assert.NotEqual(
            ScalarConversionKatFixture.Binary32RouteIdentity.PayloadSha256,
            parsed.Binary32RouteIdentity.PayloadSha256
        );
        Assert.Equal(Convert.ToHexStringLower(SHA256.HashData(bytes)), parsed.Identity.Sha256);
        Assert.Equal(ScalarConversionKatFixture.Binary32Rows.ToArray(), parsed.Binary32Rows.ToArray());
        Assert.Equal(ScalarConversionKatFixture.BFloat16Rows.ToArray(), parsed.BFloat16Rows.ToArray());
        Assert.Equal(ScalarConversionKatFixture.DoubleRoundingRows.ToArray(), parsed.DoubleRoundingRows.ToArray());
    }

    /// <summary>Verifies direct binary32 conversion against every shared asset row.</summary>
    [Theory]
    [InlineData("positive_zero", 0x0000_0000_0000_0000UL, 0x0000_0000U, Label = "positive_zero")]
    [InlineData("negative_zero", 0x8000_0000_0000_0000UL, 0x8000_0000U, Label = "negative_zero")]
    [InlineData("below_even_midpoint", 0x3FF0_0000_0FFF_FFFFUL, 0x3F80_0000U, Label = "below_even_midpoint")]
    [InlineData("even_midpoint", 0x3FF0_0000_1000_0000UL, 0x3F80_0000U, Label = "even_midpoint")]
    [InlineData("above_even_midpoint", 0x3FF0_0000_1000_0001UL, 0x3F80_0001U, Label = "above_even_midpoint")]
    [InlineData("odd_lower_midpoint", 0x3FF0_0000_3000_0000UL, 0x3F80_0002U, Label = "odd_lower_midpoint")]
    [InlineData("negative_even_midpoint", 0xBFF0_0000_1000_0000UL, 0xBF80_0000U, Label = "negative_even_midpoint")]
    [InlineData("zero_subnormal_midpoint", 0x3690_0000_0000_0000UL, 0x0000_0000U, Label = "zero_subnormal_midpoint")]
    [InlineData(
        "above_zero_subnormal_midpoint",
        0x3690_0000_0000_0001UL,
        0x0000_0001U,
        Label = "above_zero_subnormal_midpoint"
    )]
    [InlineData(
        "below_subnormal_normal_midpoint",
        0x380F_FFFF_DFFF_FFFFUL,
        0x007F_FFFFU,
        Label = "below_subnormal_normal_midpoint"
    )]
    [InlineData(
        "subnormal_normal_midpoint",
        0x380F_FFFF_E000_0000UL,
        0x0080_0000U,
        Label = "subnormal_normal_midpoint"
    )]
    [InlineData(
        "above_subnormal_normal_midpoint",
        0x380F_FFFF_E000_0001UL,
        0x0080_0000U,
        Label = "above_subnormal_normal_midpoint"
    )]
    [InlineData("normal_carry", 0x3FFF_FFFF_FFFF_FFFFUL, 0x4000_0000U, Label = "normal_carry")]
    [InlineData(
        "below_finite_overflow_midpoint",
        0x47EF_FFFF_EFFF_FFFFUL,
        0x7F7F_FFFFU,
        Label = "below_finite_overflow_midpoint"
    )]
    [InlineData("finite_overflow_midpoint", 0x47EF_FFFF_F000_0000UL, 0x7F80_0000U, Label = "finite_overflow_midpoint")]
    public void ShouldMatchSharedKnownAnswerBitsWhenBinary64IsConvertedDirectlyToBinary32(
        string caseId,
        ulong sourceBits,
        uint expectedBits
    )
    {
        // Given: an authenticated binary32 KAT row and binary64 source bits
        ScalarConversionBinary32KatRow fixtureRow = FindBinary32Row(caseId);
        double source = BitConverter.UInt64BitsToDouble(sourceBits);

        // When: binary64 is converted directly to binary32
        uint observedBits = ScalarConversionArithmetic.ToBinary32Bits(source);

        // Then: the fixture and observed bits match the expected answer
        Assert.Equal(sourceBits, fixtureRow.SourceBits);
        Assert.Equal(expectedBits, fixtureRow.ExpectedBits);
        Assert.Equal(expectedBits, observedBits);
    }

    /// <summary>Verifies direct bfloat16 conversion against every shared asset row.</summary>
    [Theory]
    [InlineData("positive_zero", 0x0000_0000_0000_0000UL, 0x0000U, Label = "positive_zero")]
    [InlineData("negative_zero", 0x8000_0000_0000_0000UL, 0x8000U, Label = "negative_zero")]
    [InlineData("below_even_midpoint", 0x3FF0_0FFF_FFFF_FFFFUL, 0x3F80U, Label = "below_even_midpoint")]
    [InlineData("even_midpoint", 0x3FF0_1000_0000_0000UL, 0x3F80U, Label = "even_midpoint")]
    [InlineData("above_even_midpoint", 0x3FF0_1000_0000_0001UL, 0x3F81U, Label = "above_even_midpoint")]
    [InlineData("odd_lower_midpoint", 0x3FF0_3000_0000_0000UL, 0x3F82U, Label = "odd_lower_midpoint")]
    [InlineData("negative_even_midpoint", 0xBFF0_1000_0000_0000UL, 0xBF80U, Label = "negative_even_midpoint")]
    [InlineData("zero_subnormal_midpoint", 0x3790_0000_0000_0000UL, 0x0000U, Label = "zero_subnormal_midpoint")]
    [InlineData(
        "above_zero_subnormal_midpoint",
        0x3790_0000_0000_0001UL,
        0x0001U,
        Label = "above_zero_subnormal_midpoint"
    )]
    [InlineData(
        "below_subnormal_normal_midpoint",
        0x380F_DFFF_FFFF_FFFFUL,
        0x007FU,
        Label = "below_subnormal_normal_midpoint"
    )]
    [InlineData("subnormal_normal_midpoint", 0x380F_E000_0000_0000UL, 0x0080U, Label = "subnormal_normal_midpoint")]
    [InlineData(
        "above_subnormal_normal_midpoint",
        0x380F_E000_0000_0001UL,
        0x0080U,
        Label = "above_subnormal_normal_midpoint"
    )]
    [InlineData("normal_carry", 0x3FFF_FFFF_FFFF_FFFFUL, 0x4000U, Label = "normal_carry")]
    [InlineData("finite_overflow_midpoint", 0x47EF_F000_0000_0000UL, 0x7F80U, Label = "finite_overflow_midpoint")]
    public void ShouldMatchSharedKnownAnswerBitsWhenBinary64IsConvertedDirectlyToBFloat16(
        string caseId,
        ulong sourceBits,
        uint expectedBitsValue
    )
    {
        // Given: an authenticated bfloat16 KAT row and binary64 source bits
        ScalarConversionBFloat16KatRow fixtureRow = FindBFloat16Row(caseId);
        ushort expectedBits = checked((ushort)expectedBitsValue);
        double source = BitConverter.UInt64BitsToDouble(sourceBits);

        // When: binary64 is converted directly to bfloat16
        ushort observedBits = ScalarConversionArithmetic.ToBFloat16Bits(source);

        // Then: the fixture and observed bits match the expected answer
        Assert.Equal(sourceBits, fixtureRow.SourceBits);
        Assert.Equal(expectedBits, fixtureRow.ExpectedBits);
        Assert.Equal(expectedBits, observedBits);
    }

    /// <summary>Verifies the forbidden binary32 intermediate is observable on every witness.</summary>
    [Theory]
    [InlineData(
        "above_even_midpoint_erased_by_fp32",
        0x3FF0_1000_0800_0000UL,
        0x3F81U,
        0x3F80U,
        Label = "above_even_midpoint_erased_by_fp32"
    )]
    [InlineData(
        "below_odd_midpoint_erased_by_fp32",
        0x3FF0_2FFF_F800_0000UL,
        0x3F81U,
        0x3F82U,
        Label = "below_odd_midpoint_erased_by_fp32"
    )]
    [InlineData(
        "above_zero_subnormal_midpoint_erased_by_fp32",
        0x3790_0008_0000_0000UL,
        0x0001U,
        0x0000U,
        Label = "above_zero_subnormal_midpoint_erased_by_fp32"
    )]
    public void ShouldDiscriminateDoubleRoundingWhenBinary64WouldPassThroughBinary32(
        string caseId,
        ulong sourceBits,
        uint expectedDirectBitsValue,
        uint expectedViaBinary32BitsValue
    )
    {
        // Given: an authenticated double-rounding witness and both expected results
        ScalarConversionDoubleRoundingKatRow fixtureRow = FindDoubleRoundingRow(caseId);
        ushort expectedDirectBits = checked((ushort)expectedDirectBitsValue);
        ushort expectedViaBinary32Bits = checked((ushort)expectedViaBinary32BitsValue);
        double source = BitConverter.UInt64BitsToDouble(sourceBits);

        // When: the source is converted directly and through binary32
        ushort directBits = ScalarConversionArithmetic.ToBFloat16Bits(source);
        double binary32Intermediate = BitConverter.UInt32BitsToSingle(
            ScalarConversionArithmetic.ToBinary32Bits(source)
        );
        ushort viaBinary32Bits = ScalarConversionArithmetic.ToBFloat16Bits(binary32Intermediate);

        // Then: both paths match the witness and produce distinct bfloat16 bits
        Assert.Equal(sourceBits, fixtureRow.SourceBits);
        Assert.Equal(expectedDirectBits, fixtureRow.ExpectedDirectBits);
        Assert.Equal(expectedViaBinary32Bits, fixtureRow.ExpectedViaBinary32Bits);
        Assert.Equal(expectedDirectBits, directBits);
        Assert.Equal(expectedViaBinary32Bits, viaBinary32Bits);
        Assert.NotEqual(directBits, viaBinary32Bits);
    }

    private static ScalarConversionBinary32KatRow FindBinary32Row(string caseId)
    {
        foreach (ScalarConversionBinary32KatRow row in ScalarConversionKatFixture.Binary32Rows)
        {
            if (string.Equals(row.CaseId, caseId, StringComparison.Ordinal))
            {
                return row;
            }
        }

        throw new InvalidDataException($"Authenticated binary32 KAT row {caseId} is missing.");
    }

    private static ScalarConversionBFloat16KatRow FindBFloat16Row(string caseId)
    {
        foreach (ScalarConversionBFloat16KatRow row in ScalarConversionKatFixture.BFloat16Rows)
        {
            if (string.Equals(row.CaseId, caseId, StringComparison.Ordinal))
            {
                return row;
            }
        }

        throw new InvalidDataException($"Authenticated bfloat16 KAT row {caseId} is missing.");
    }

    private static ScalarConversionDoubleRoundingKatRow FindDoubleRoundingRow(string caseId)
    {
        foreach (ScalarConversionDoubleRoundingKatRow row in ScalarConversionKatFixture.DoubleRoundingRows)
        {
            if (string.Equals(row.CaseId, caseId, StringComparison.Ordinal))
            {
                return row;
            }
        }

        throw new InvalidDataException($"Authenticated double-rounding KAT row {caseId} is missing.");
    }

    private static void AssertGenerationIdentity(ScalarConversionKatGenerationIdentity identity, string resourceName)
    {
        Assert.Equal("canonical_r32_pinned_numpy_2_5_5_v1", identity.CanonicalNumericsId);
        Assert.Equal("canonical_scalar_conversion_kat_generator_v1", identity.GeneratorId);
        using Stream stream = typeof(ScalarConversionKatFixture).Assembly.GetManifestResourceStream(resourceName)
            ?? throw new InvalidDataException("The selected scalar-conversion resource is missing.");
        using JsonDocument document = JsonDocument.Parse(stream);
        JsonElement generation = document.RootElement.GetProperty("generation_identity");
        Assert.Equal(ConsumedVersions.FromRecord(generation), identity.ConsumedVersions);
        Assert.Equal(
            generation.GetProperty("input_files").EnumerateArray().Select(input => input.GetString()),
            identity.InputFiles
        );
    }

    private static void AssertRouteIdentity(
        ScalarConversionKatRouteIdentity identity,
        string routeId,
        string destinationDType,
        int vectorCount
    )
    {
        Assert.Equal(routeId, identity.RouteId);
        Assert.Equal("fp64", identity.SourceDType);
        Assert.Equal(destinationDType, identity.DestinationDType);
        Assert.Equal("round_to_nearest_ties_to_even", identity.Rounding);
        Assert.Equal(0, identity.IntermediateDTypeCount);
        Assert.Equal(vectorCount, identity.VectorCount);
    }
}
