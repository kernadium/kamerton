using System;
using System.Collections.Generic;
using System.IO;
using System.Text.Json;
using static Kamerton.Educational.DataType.ScalarConversionKatJson;

namespace Kamerton.Educational.DataType;

internal static class ScalarConversionKatRouteParser
{
    internal static (
        ScalarConversionKatRouteIdentity Identity,
        ScalarConversionBinary32KatRow[] Rows
    ) ParseBinary32Route(JsonElement routes)
    {
        JsonElement route = routes.GetProperty(ScalarConversionKatFixture.ExpectedBinary32RouteId);
        ScalarConversionKatRouteIdentity identity = ParseRouteIdentity(
            route,
            ScalarConversionKatFixture.ExpectedBinary32RouteId,
            "fp32",
            ScalarConversionKatFixture.ExpectedBinary32RowCount
        );
        ScalarConversionBinary32KatRow[] rows = new ScalarConversionBinary32KatRow[
            ScalarConversionKatFixture.ExpectedBinary32RowCount
        ];
        HashSet<string> caseIds = [with(StringComparer.Ordinal)];
        int index = 0;
        foreach (JsonElement row in route.GetProperty("vectors").EnumerateArray())
        {
            RequireVectorRow(row, caseIds, out string caseId, out ulong sourceBits);
            uint expectedBits = ParseHex32(row, "expected_destination_bits");
            rows[index++] = new ScalarConversionBinary32KatRow(caseId, sourceBits, expectedBits);
        }

        return (identity, rows);
    }

    internal static (
        ScalarConversionKatRouteIdentity Identity,
        ScalarConversionBFloat16KatRow[] Rows
    ) ParseBFloat16Route(JsonElement routes)
    {
        JsonElement route = routes.GetProperty(ScalarConversionKatFixture.ExpectedBFloat16RouteId);
        ScalarConversionKatRouteIdentity identity = ParseRouteIdentity(
            route,
            ScalarConversionKatFixture.ExpectedBFloat16RouteId,
            "bf16",
            ScalarConversionKatFixture.ExpectedBFloat16RowCount
        );
        ScalarConversionBFloat16KatRow[] rows = new ScalarConversionBFloat16KatRow[
            ScalarConversionKatFixture.ExpectedBFloat16RowCount
        ];
        HashSet<string> caseIds = [with(StringComparer.Ordinal)];
        int index = 0;
        foreach (JsonElement row in route.GetProperty("vectors").EnumerateArray())
        {
            RequireVectorRow(row, caseIds, out string caseId, out ulong sourceBits);
            ushort expectedBits = ParseHex16(row, "expected_destination_bits");
            rows[index++] = new ScalarConversionBFloat16KatRow(caseId, sourceBits, expectedBits);
        }

        return (identity, rows);
    }

    internal static (
        ScalarConversionKatWitnessIdentity Identity,
        ScalarConversionDoubleRoundingKatRow[] Rows
    ) ParseDoubleRoundingWitnesses(JsonElement witnesses)
    {
        RequireFields(witnesses, [ScalarConversionKatFixture.ExpectedBFloat16RouteId], "negative_witnesses");
        JsonElement values = witnesses.GetProperty(ScalarConversionKatFixture.ExpectedBFloat16RouteId);
        RequireArrayCount(values, ScalarConversionKatFixture.ExpectedDoubleRoundingRowCount, "negative witnesses");
        ScalarConversionDoubleRoundingKatRow[] rows = new ScalarConversionDoubleRoundingKatRow[
            ScalarConversionKatFixture.ExpectedDoubleRoundingRowCount
        ];
        HashSet<string> caseIds = [with(StringComparer.Ordinal)];
        int index = 0;
        foreach (JsonElement value in values.EnumerateArray())
        {
            rows[index++] = ParseDoubleRoundingWitness(value, caseIds);
        }

        return (
            new ScalarConversionKatWitnessIdentity(
                ScalarConversionKatFixture.ExpectedBFloat16RouteId,
                "fp64",
                "fp32",
                "bf16",
                ScalarConversionKatFixture.ExpectedDoubleRoundingRowCount,
                PayloadSha256(values)
            ),
            rows
        );
    }

    private static ScalarConversionKatRouteIdentity ParseRouteIdentity(
        JsonElement route,
        string expectedRouteId,
        string expectedDestinationDType,
        int expectedVectorCount
    )
    {
        RequireFields(
            route,
            ["destination_dtype", "intermediate_dtypes", "rounding", "route_id", "source_dtype", "vectors"],
            $"route {expectedRouteId}"
        );
        RequireEqual(RequiredString(route, "route_id"), expectedRouteId, "route_id");
        RequireEqual(RequiredString(route, "source_dtype"), "fp64", "source_dtype");
        RequireEqual(RequiredString(route, "destination_dtype"), expectedDestinationDType, "destination_dtype");
        RequireEqual(RequiredString(route, "rounding"), ScalarConversionKatFixture.ExpectedRounding, "rounding");
        RequireArrayCount(route.GetProperty("intermediate_dtypes"), 0, "intermediate_dtypes");
        RequireArrayCount(route.GetProperty("vectors"), expectedVectorCount, "vectors");
        return new ScalarConversionKatRouteIdentity(
            expectedRouteId,
            "fp64",
            expectedDestinationDType,
            ScalarConversionKatFixture.ExpectedRounding,
            0,
            expectedVectorCount,
            PayloadSha256(route)
        );
    }

    private static ScalarConversionDoubleRoundingKatRow ParseDoubleRoundingWitness(
        JsonElement value,
        HashSet<string> caseIds
    )
    {
        RequireFields(
            value,
            [
                "case_id",
                "comparison_path",
                "direct_destination_bits",
                "outputs_differ",
                "source_bits",
                "via_fp32_destination_bits",
            ],
            "negative witness"
        );
        string caseId = RequiredUniqueCaseId(value, caseIds);
        RequireComparisonPath(value.GetProperty("comparison_path"));
        if (value.GetProperty("outputs_differ").ValueKind != JsonValueKind.True)
        {
            throw new InvalidDataException("Conversion KAT witness outputs must differ.");
        }

        ulong sourceBits = ParseFiniteBinary64(value, "source_bits");
        ushort directBits = ParseHex16(value, "direct_destination_bits");
        ushort viaBinary32Bits = ParseHex16(value, "via_fp32_destination_bits");
        return directBits != viaBinary32Bits
            ? new ScalarConversionDoubleRoundingKatRow(caseId, sourceBits, directBits, viaBinary32Bits)
            : throw new InvalidDataException("Conversion KAT witness outputs must be distinct.");
    }

    private static void RequireVectorRow(
        JsonElement row,
        HashSet<string> caseIds,
        out string caseId,
        out ulong sourceBits
    )
    {
        RequireFields(row, ["case_id", "expected_destination_bits", "source_bits"], "conversion vector");
        caseId = RequiredUniqueCaseId(row, caseIds);
        sourceBits = ParseFiniteBinary64(row, "source_bits");
    }

    private static string RequiredUniqueCaseId(JsonElement value, HashSet<string> caseIds)
    {
        string caseId = RequiredString(value, "case_id");
        return caseIds.Add(caseId)
            ? caseId
            : throw new InvalidDataException("Conversion KAT case identifiers must be unique.");
    }

    private static void RequireComparisonPath(JsonElement path)
    {
        RequireArrayCount(path, 3, "comparison_path");
        string[] expected = ["fp64", "fp32", "bf16"];
        int index = 0;
        foreach (JsonElement value in path.EnumerateArray())
        {
            RequireEqual(RequiredString(value, "comparison_path item"), expected[index++], "comparison_path");
        }
    }
}
