using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.SnapshotArtifacts;
using static Kamerton.Educational.DataType.ScalarConversionKatJson;

namespace Kamerton.Educational.DataType;

/// <summary>Captures generator metadata after shared native semantic validation.</summary>
internal static class ScalarConversionKatGeneration
{
    internal static ScalarConversionKatGenerationIdentity Parse(JsonElement value)
    {
        try
        {
            ConsumedVersions versions = SnapshotGeneration.Validate(value);
            string[] inputs =
            [
                .. value.GetProperty("input_files").EnumerateArray().Select(input => input.GetString()!),
            ];
            return new ScalarConversionKatGenerationIdentity(
                RequiredString(value, "canonical_numerics_id"),
                RequiredString(value, "generator_id"),
                Array.AsReadOnly(inputs),
                versions
            );
        }
        catch (Exception error)
            when (error is JsonException or ArgumentException or InvalidOperationException or KeyNotFoundException)
        {
            throw new InvalidDataException(
                "Scalar-conversion KAT generation metadata is malformed or incompatible.",
                error
            );
        }
    }
}
