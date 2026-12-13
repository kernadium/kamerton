using System;
using System.Collections.Generic;
using System.Globalization;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.SnapshotArtifacts;

namespace Kamerton.RunnerSupport.RequestContracts;

/// <summary>Authenticates the canonical request-local coordinate leaf before any reset material is generated.</summary>
internal static class ResetSelection
{
    internal static IReadOnlyList<NeuronCoordinate> Read(
        string requestPath,
        ArtifactReference artifact,
        ModelConfiguration model
    )
    {
        byte[] bytes = ArtifactPath.ReadAuthenticatedMetadata(requestPath, artifact);
        using JsonDocument document = JsonDocument.Parse(RequestSelectionJson.CanonicalBytes(bytes));
        try
        {
            SnapshotJson.RequireFields(document.RootElement, "selected_coordinates");
            JsonElement values = document.RootElement.GetProperty("selected_coordinates");
            SnapshotJson.RequireArray(values);
            List<NeuronCoordinate> coordinates = [];
            NeuronCoordinate? previous = null;
            foreach (JsonElement value in values.EnumerateArray())
            {
                SnapshotJson.RequireFields(value, "block_number", "intermediate_index");
                NeuronCoordinate coordinate = NeuronCoordinateAdmission.Read(
                    Ordinal(value.GetProperty("block_number")),
                    Ordinal(value.GetProperty("intermediate_index"))
                );
                if (
                    coordinate.BlockNumber >= model.BlockCount
                    || coordinate.IntermediateIndex >= model.IntermediateWidth
                    || (previous is NeuronCoordinate prior && coordinate.CompareTo(prior) <= 0)
                )
                {
                    throw new ArgumentException(
                        "Reset coordinates must be in range, unique and numerically ascending."
                    );
                }

                coordinates.Add(coordinate);
                previous = coordinate;
            }

            return coordinates.Count > 0
                ? coordinates.AsReadOnly()
                : throw new ArgumentException("Reset requires at least one selected coordinate.");
        }
        catch (JsonException error)
        {
            throw new ArgumentException("Reset selection has invalid declared fields or values.", error);
        }
    }

    private static int Ordinal(JsonElement value)
    {
        string text =
            value.ValueKind == JsonValueKind.String
                ? value.GetString()!
                : throw new ArgumentException("Reset coordinates must use unsigned decimal strings.");
        return
            int.TryParse(text, NumberStyles.None, CultureInfo.InvariantCulture, out int ordinal)
            && ordinal.ToString(CultureInfo.InvariantCulture) == text
            ? ordinal
            : throw new ArgumentException("Reset coordinate is outside its canonical dimension domain.");
    }
}
