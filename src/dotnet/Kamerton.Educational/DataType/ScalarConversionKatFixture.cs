using System;
using System.Collections.Generic;
using System.IO;
using Kamerton.Contracts.V1.Configuration;

namespace Kamerton.Educational.DataType;

internal readonly record struct ScalarConversionKatGenerationIdentity(
    string CanonicalNumericsId,
    string GeneratorId,
    IReadOnlyList<string> InputFiles,
    ConsumedVersions ConsumedVersions
);

internal readonly record struct ScalarConversionKatIdentity(
    string SourcePath,
    int ByteCount,
    string Sha256,
    string Schema,
    string ContractId,
    string AssetId,
    string GoldenStatus,
    ScalarConversionKatGenerationIdentity GenerationIdentity
);

internal readonly record struct ScalarConversionKatRouteIdentity(
    string RouteId,
    string SourceDType,
    string DestinationDType,
    string Rounding,
    int IntermediateDTypeCount,
    int VectorCount,
    string PayloadSha256
);

internal readonly record struct ScalarConversionKatWitnessIdentity(
    string RouteId,
    string SourceDType,
    string IntermediateDType,
    string DestinationDType,
    int WitnessCount,
    string PayloadSha256
);

internal readonly record struct ScalarConversionBinary32KatRow(string CaseId, ulong SourceBits, uint ExpectedBits);

internal readonly record struct ScalarConversionBFloat16KatRow(string CaseId, ulong SourceBits, ushort ExpectedBits);

internal readonly record struct ScalarConversionDoubleRoundingKatRow(
    string CaseId,
    ulong SourceBits,
    ushort ExpectedDirectBits,
    ushort ExpectedViaBinary32Bits
);

/// <summary>Validates direct-RNE scalar-conversion KAT payloads independently of generator metadata.</summary>
internal static class ScalarConversionKatFixture
{
    internal const string SourcePath = "spec/assets/conversion-kat/scalar-conversion-kat.v1.json";
    internal const string ExpectedSchema = "kamerton.scalar-conversion-kat/v1";
    internal const string ExpectedContractId = "kamerton:scalar_conversion_kat:1.0";
    internal const string ExpectedAssetId = "scalar_conversion_direct_rne_v1";
    internal const string ExpectedGoldenStatus = "v1";
    internal const string ExpectedBinary32RouteId = "fp64_to_fp32_direct_rne_v1";
    internal const string ExpectedBFloat16RouteId = "fp64_to_bf16_direct_rne_v1";
    internal const string ExpectedRounding = "round_to_nearest_ties_to_even";
    internal const string ExpectedCanonicalNumericsId = "canonical_r32_pinned_numpy_2_5_5_v1";
    internal const string ExpectedGeneratorId = "canonical_scalar_conversion_kat_generator_v1";
    internal const int ExpectedBinary32RowCount = 15;
    internal const int ExpectedBFloat16RowCount = 14;
    internal const int ExpectedDoubleRoundingRowCount = 3;

    private const string ResourceName = "Kamerton.Educational.Fixtures.conversion_kat.scalar-conversion-kat.v1.json";
    private static readonly Lazy<AuthenticatedScalarConversionKat> LoadedFixture = new(() =>
        ScalarConversionKatParser.Authenticate(ReadEmbeddedPayload())
    );

    internal static ScalarConversionKatIdentity Identity => LoadedFixture.Value.Identity;

    internal static ScalarConversionKatRouteIdentity Binary32RouteIdentity => LoadedFixture.Value.Binary32RouteIdentity;

    internal static ScalarConversionKatRouteIdentity BFloat16RouteIdentity => LoadedFixture.Value.BFloat16RouteIdentity;

    internal static ScalarConversionKatWitnessIdentity DoubleRoundingWitnessIdentity =>
        LoadedFixture.Value.DoubleRoundingWitnessIdentity;

    internal static ReadOnlySpan<ScalarConversionBinary32KatRow> Binary32Rows => LoadedFixture.Value.Binary32Rows;

    internal static ReadOnlySpan<ScalarConversionBFloat16KatRow> BFloat16Rows => LoadedFixture.Value.BFloat16Rows;

    internal static ReadOnlySpan<ScalarConversionDoubleRoundingKatRow> DoubleRoundingRows =>
        LoadedFixture.Value.DoubleRoundingRows;

    private static byte[] ReadEmbeddedPayload()
    {
        using Stream stream = typeof(ScalarConversionKatFixture).Assembly.GetManifestResourceStream(ResourceName)
            ?? throw new InvalidDataException($"Embedded scalar-conversion fixture {ResourceName} is absent.");
        byte[] payload = new byte[checked((int)stream.Length)];
        stream.ReadExactly(payload);
        return stream.ReadByte() == -1
            ? payload
            : throw new InvalidDataException($"Embedded {SourcePath} contains bytes beyond its authenticated extent.");
    }
}

internal sealed class AuthenticatedScalarConversionKat
{
    private readonly ScalarConversionBFloat16KatRow[] bfloat16Rows;
    private readonly ScalarConversionBinary32KatRow[] binary32Rows;
    private readonly ScalarConversionDoubleRoundingKatRow[] doubleRoundingRows;

    internal AuthenticatedScalarConversionKat(
        ScalarConversionKatIdentity identity,
        ScalarConversionKatRouteIdentity binary32RouteIdentity,
        ScalarConversionKatRouteIdentity bfloat16RouteIdentity,
        ScalarConversionKatWitnessIdentity doubleRoundingWitnessIdentity,
        ScalarConversionBinary32KatRow[] binary32Rows,
        ScalarConversionBFloat16KatRow[] bfloat16Rows,
        ScalarConversionDoubleRoundingKatRow[] doubleRoundingRows
    )
    {
        Identity = identity;
        Binary32RouteIdentity = binary32RouteIdentity;
        BFloat16RouteIdentity = bfloat16RouteIdentity;
        DoubleRoundingWitnessIdentity = doubleRoundingWitnessIdentity;
        this.binary32Rows = binary32Rows;
        this.bfloat16Rows = bfloat16Rows;
        this.doubleRoundingRows = doubleRoundingRows;
    }

    internal ScalarConversionKatIdentity Identity { get; }

    internal ScalarConversionKatRouteIdentity Binary32RouteIdentity { get; }

    internal ScalarConversionKatRouteIdentity BFloat16RouteIdentity { get; }

    internal ScalarConversionKatWitnessIdentity DoubleRoundingWitnessIdentity { get; }

    internal ReadOnlySpan<ScalarConversionBinary32KatRow> Binary32Rows => binary32Rows;

    internal ReadOnlySpan<ScalarConversionBFloat16KatRow> BFloat16Rows => bfloat16Rows;

    internal ReadOnlySpan<ScalarConversionDoubleRoundingKatRow> DoubleRoundingRows => doubleRoundingRows;
}
