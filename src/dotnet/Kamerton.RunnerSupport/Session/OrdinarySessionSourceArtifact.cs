using System;
using System.Globalization;
using System.IO;
using System.Text;
using System.Text.Json;
using Kamerton.Contracts.V1;

namespace Kamerton.RunnerSupport.Session;

/// <summary>
/// Reads the existing private file record through ordinary contained, nonsymlink, exact-byte metadata admission.
/// </summary>
internal static class OrdinarySessionSourceArtifact
{
    internal const string ReferenceEnvironmentVariable = "KAMERTON_SOURCE_BINDING_REFERENCE";
    internal const string FileName = "source-binding.json";
    private static readonly string[] Fields = ["byte_count", "path", "sha256"];

    internal static JsonElement Read(string requestPath, string? reference)
    {
        if (reference is null || Encoding.UTF8.GetByteCount(reference) > RunnerRequestMechanics.MaximumRequestByteCount)
        {
            throw new InvalidDataException("Ordinary session requires its bounded private source artifact reference.");
        }
        JsonElement record = OrdinarySessionJson.Parse(Encoding.UTF8.GetBytes(reference));
        OrdinarySessionJson.RequireFields(record, Fields);
        if (
            record.GetProperty("path").ValueKind != JsonValueKind.String
            || record.GetProperty("path").GetString() != FileName
            || record.GetProperty("sha256").ValueKind != JsonValueKind.String
        )
        {
            throw new JsonException("Session source reference requires its exact owned basename and SHA-256.");
        }
        long count = OrdinarySessionJson.Integer(
            record.GetProperty("byte_count"),
            1,
            RunnerRequestMechanics.MaximumRequestByteCount
        );
        // Adapt the private existing file_record to the existing metadata reader.
        // These internal reader arguments add no transmitted field or source identity.
        ArtifactReference artifact = new(
            "source_binding",
            ProtocolConstants.ContractId,
            "application/json",
            FileName,
            count.ToString(CultureInfo.InvariantCulture),
            record.GetProperty("sha256").GetString()!
        );
        try
        {
            return OrdinarySessionJson.Parse(ArtifactPath.ReadAuthenticatedMetadata(requestPath, artifact));
        }
        catch (ArgumentException error)
        {
            throw new InvalidDataException("Session source file reference is malformed.", error);
        }
    }
}
