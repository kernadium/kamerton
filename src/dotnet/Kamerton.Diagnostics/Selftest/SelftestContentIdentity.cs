using System;
using System.Globalization;
using System.Security.Cryptography;
using System.Text.Json.Serialization;
using Kamerton.Contracts.V1;
using Kamerton.SnapshotArtifacts;
using Kamerton.SnapshotArtifacts.Selftest;

namespace Kamerton.Diagnostics.Selftest;

/// <summary>Existing ArtifactReference content projection; no output path or fixture-wrapper identity.</summary>
internal sealed record SelftestContentIdentity(
    [property: JsonPropertyName("name")] string Name,
    [property: JsonPropertyName("contract_id")] string ContractId,
    [property: JsonPropertyName("media_type")] string MediaType,
    [property: JsonPropertyName("byte_count")] string ByteCount,
    [property: JsonPropertyName("sha256")] string Sha256
)
{
    internal static SelftestContentIdentity Exact(string fixtureId, byte[] payload)
    {
        (string name, string contract, string media) = CommonRole(fixtureId);
        return new(
            name,
            contract,
            media,
            payload.LongLength.ToString(CultureInfo.InvariantCulture),
            Convert.ToHexStringLower(SHA256.HashData(payload))
        );
    }

    internal static (string Name, string Contract, string Media) CommonRole(string fixtureId)
    {
        return fixtureId switch
        {
            "dtype_scalar_conversion_kat" => (
                "scalar_conversion",
                ProtocolConstants.ContractId,
                "application/octet-stream"
            ),
            "normal_random_numbers_kat" => (
                "normal_random_numbers",
                ProtocolConstants.ContractId,
                "application/octet-stream"
            ),
            "random_permutation_kat" => (
                "random_permutation",
                ProtocolConstants.ContractId,
                "application/octet-stream"
            ),
            "initialization_kat" => (
                "initial_parameters",
                "kamerton:tensorpack:1.0",
                "application/vnd.kamerton.tensorpack.v1"
            ),
            _ => throw new ArgumentException("No selected common selftest output identity exists for this fixture."),
        };
    }

    internal static SelftestContentIdentity Retained(RetainedSelftestArtifact payload)
    {
        ArtifactReference identity = payload.Identity;
        return new(identity.Name, identity.ContractId, identity.MediaType, identity.ByteCount, identity.Sha256);
    }

    internal static SelftestContentIdentity Observed(string name, SnapshotArtifactSource payload)
    {
        return new(
            name,
            "kamerton:tensorpack:1.0",
            "application/vnd.kamerton.tensorpack.v1",
            payload.ByteCount.ToString(CultureInfo.InvariantCulture),
            payload.Sha256
        );
    }
}
