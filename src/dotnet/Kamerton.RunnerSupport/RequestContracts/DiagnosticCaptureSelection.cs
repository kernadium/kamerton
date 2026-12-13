using System;
using System.Text.Json;
using Kamerton.Contracts.Configuration;
using Kamerton.Contracts.V1;
using Kamerton.SnapshotArtifacts;

namespace Kamerton.RunnerSupport.RequestContracts;

/// <summary>Authenticates the closed request-local selection before any numerical execution.</summary>
internal static class DiagnosticCaptureSelection
{
    internal static GraphDiagnosticCapture Read(string requestPath, ArtifactReference artifact)
    {
        byte[] payload = ArtifactPath.ReadAuthenticatedMetadata(requestPath, artifact);
        return Decode(payload);
    }

    internal static GraphDiagnosticCapture Decode(ReadOnlySpan<byte> payload)
    {
        byte[] canonical = RequestSelectionJson.CanonicalBytes(payload);
        using JsonDocument document = JsonDocument.Parse(canonical);
        SnapshotJson.RequireFields(document.RootElement, "signal_groups");
        JsonElement groups = document.RootElement.GetProperty("signal_groups");
        SnapshotJson.RequireArray(groups);
        if (groups.GetArrayLength() == 0)
        {
            throw new ArgumentException("Diagnostic selection must not be empty.");
        }

        GraphDiagnosticCapture selection = GraphDiagnosticCapture.None;
        string? previous = null;
        foreach (JsonElement group in groups.EnumerateArray())
        {
            string name =
                group.ValueKind == JsonValueKind.String
                    ? group.GetString()!
                    : throw new JsonException("Diagnostic signal groups must be strings.");
            if (previous is not null && string.CompareOrdinal(previous, name) >= 0)
            {
                throw new ArgumentException("Diagnostic selection must be unique and UTF-8 name sorted.");
            }

            selection |= name switch
            {
                "gated_activation_gradients" => GraphDiagnosticCapture.GatedActivationGradients,
                "layer_activation_gradients" => GraphDiagnosticCapture.LayerActivationGradients,
                "output_gradient" => GraphDiagnosticCapture.OutputGradient,
                "per_sample_losses" => GraphDiagnosticCapture.PerSampleLosses,
                _ => throw new ArgumentException("Diagnostic selection contains an unknown signal group."),
            };
            previous = name;
        }

        return selection;
    }
}

/// <summary>Exact encoding shared by the existing request-local selection leaves.</summary>
internal static class RequestSelectionJson
{
    internal static byte[] CanonicalBytes(ReadOnlySpan<byte> payload)
    {
        return RunnerRequestMechanics.RequireCanonicalSelectionBytes(
            payload,
            "Request selection must contain strict UTF-8 bytes.",
            "Request selection must use exact RFC 8785 bytes."
        );
    }
}
