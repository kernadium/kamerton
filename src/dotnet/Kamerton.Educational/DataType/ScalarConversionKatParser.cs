using System;
using System.IO;
using System.Security.Cryptography;
using System.Text.Json;
using static Kamerton.Educational.DataType.ScalarConversionKatJson;
using static Kamerton.Educational.DataType.ScalarConversionKatRouteParser;

namespace Kamerton.Educational.DataType;

internal static class ScalarConversionKatParser
{
    internal static AuthenticatedScalarConversionKat Authenticate(byte[] payload)
    {
        ArgumentNullException.ThrowIfNull(payload);
        try
        {
            return ParsePayload(payload);
        }
        catch (JsonException error)
        {
            throw new InvalidDataException("Scalar-conversion KAT payload is malformed JSON.", error);
        }
    }

    private static AuthenticatedScalarConversionKat ParsePayload(byte[] payload)
    {
        string observedSha256 = Convert.ToHexStringLower(SHA256.HashData(payload));
        using JsonDocument document = JsonDocument.Parse(payload);
        JsonElement root = document.RootElement;
        RequireFields(
            root,
            [
                "asset_id",
                "contract_id",
                "generation_identity",
                "golden_status",
                "negative_witnesses",
                "routes",
                "schema",
            ],
            "asset root"
        );
        RequireRootIdentities(root);

        ScalarConversionKatGenerationIdentity generation = ParseGenerationIdentity(
            root.GetProperty("generation_identity")
        );
        JsonElement routes = root.GetProperty("routes");
        RequireFields(
            routes,
            [ScalarConversionKatFixture.ExpectedBFloat16RouteId, ScalarConversionKatFixture.ExpectedBinary32RouteId],
            "routes"
        );
        (ScalarConversionKatRouteIdentity binary32Identity, ScalarConversionBinary32KatRow[] binary32Rows) =
            ParseBinary32Route(routes);
        (ScalarConversionKatRouteIdentity bfloat16Identity, ScalarConversionBFloat16KatRow[] bfloat16Rows) =
            ParseBFloat16Route(routes);
        (ScalarConversionKatWitnessIdentity witnessIdentity, ScalarConversionDoubleRoundingKatRow[] witnessRows) =
            ParseDoubleRoundingWitnesses(root.GetProperty("negative_witnesses"));
        ScalarConversionKatIdentity identity = new(
            ScalarConversionKatFixture.SourcePath,
            payload.Length,
            observedSha256,
            ScalarConversionKatFixture.ExpectedSchema,
            ScalarConversionKatFixture.ExpectedContractId,
            ScalarConversionKatFixture.ExpectedAssetId,
            ScalarConversionKatFixture.ExpectedGoldenStatus,
            generation
        );
        return new AuthenticatedScalarConversionKat(
            identity,
            binary32Identity,
            bfloat16Identity,
            witnessIdentity,
            binary32Rows,
            bfloat16Rows,
            witnessRows
        );
    }

    private static void RequireRootIdentities(JsonElement root)
    {
        RequireEqual(RequiredString(root, "schema"), ScalarConversionKatFixture.ExpectedSchema, "schema");
        RequireEqual(RequiredString(root, "contract_id"), ScalarConversionKatFixture.ExpectedContractId, "contract_id");
        RequireEqual(RequiredString(root, "asset_id"), ScalarConversionKatFixture.ExpectedAssetId, "asset_id");
        RequireEqual(
            RequiredString(root, "golden_status"),
            ScalarConversionKatFixture.ExpectedGoldenStatus,
            "golden_status"
        );
    }

    private static ScalarConversionKatGenerationIdentity ParseGenerationIdentity(JsonElement value)
    {
        ScalarConversionKatGenerationIdentity generation = ScalarConversionKatGeneration.Parse(value);
        RequireGenerationScalarIdentities(generation);
        return generation;
    }

    private static void RequireGenerationScalarIdentities(ScalarConversionKatGenerationIdentity value)
    {
        RequireEqual(
            value.CanonicalNumericsId,
            ScalarConversionKatFixture.ExpectedCanonicalNumericsId,
            "canonical_numerics_id"
        );
        RequireEqual(value.GeneratorId, ScalarConversionKatFixture.ExpectedGeneratorId, "generator_id");
    }
}
