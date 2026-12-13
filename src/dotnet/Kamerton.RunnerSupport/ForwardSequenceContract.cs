using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.SnapshotArtifacts;

namespace Kamerton.RunnerSupport;

/// <summary>Closed contract parameters for reading one authenticated RFC 8785 sequence-control count.</summary>
internal sealed record SequenceControlSpec(
    string ControlRole,
    string ControlSchema,
    string CountField,
    int MinimumCount,
    int MaximumCount,
    string InvalidControlMessage
);

/// <summary>Backend-free admission of the ordinary finite forward input list and authenticated count.</summary>
internal static class ForwardSequenceContract
{
    internal const string ControlRole = "forward_sequence_control";
    internal const string ControlSchema = "kamerton.forward-sequence-control/v1";

    // This bounds actual forwards; the conservative K allowance is the
    // training-derived MEAS retained-file budget, not a graph arithmetic limit.
    internal const int MaximumForwardCount = 4096;

    // Upper bound checked on session work counts, never a requested allocation or number of inputs.
    internal const int MaximumSessionWorkLimit = 2_147_483_647;
    internal const int MaximumDistinctInputs = CyclicTrainProducerReport.MaximumPairs;

    internal static bool IsSequence(EngineRequest request)
    {
        return request.Inputs.Any(input =>
            input.Name == ControlRole || input.Name.StartsWith("step_", StringComparison.Ordinal)
        );
    }

    internal static IReadOnlyList<ArtifactReference> OrderedInputs(EngineRequest request)
    {
        ArtifactReference[] ordered =
        [
            .. request
                .Inputs.Where(input => input.Name.StartsWith("step_", StringComparison.Ordinal))
                .OrderBy(input => input.Name, StringComparer.Ordinal),
        ];
        if (ordered.Length is 0 or > MaximumDistinctInputs)
        {
            throw new ArgumentException("forward sequence input-file count is outside its 1..2045 resource domain.");
        }
        if (ordered.Select(input => (input.ByteCount, input.Sha256)).Distinct().Count() != ordered.Length)
        {
            throw new ArgumentException("forward sequence requires distinct input artifact identities.");
        }
        for (int index = 0; index < ordered.Length; index++)
        {
            string expected = "step_" + index.ToString("D8", CultureInfo.InvariantCulture) + "_input";
            if (ordered[index].Name != expected)
            {
                throw new ArgumentException("forward input roles require contiguous eight-digit ordinals from zero.");
            }
        }
        return ordered;
    }

    internal static void RequireEnvelope(EngineRequest request)
    {
        IReadOnlyList<ArtifactReference> ordered = OrderedInputs(request);
        HashSet<string> inputs = [with(StringComparer.Ordinal)];
        foreach (ArtifactReference input in request.Inputs)
        {
            bool metadata = input.Name is "parameter_state_report" or "last_reset_event" or ControlRole;
            RequireIdentity(input.ContractId, input.MediaType, metadata);
            if (!inputs.Add(input.Name))
            {
                throw new ArgumentException("forward sequence input roles must be unique.");
            }
        }
        bool report = inputs.Remove("parameter_state_report");
        if (inputs.Remove("last_reset_event") && !report)
        {
            throw new ArgumentException("forward last_reset_event requires parameter_state_report.");
        }
        inputs.ExceptWith(ordered.Select(input => input.Name));
        if (
            !inputs.SetEquals(["parameters", ControlRole])
            || request.ExpectedOutputs.Count != 1
            || request.ExpectedOutputs[0].Name != "output"
        )
        {
            throw new ArgumentException("forward sequence requires weights only and one final output.");
        }
        OutputDeclaration output = request.ExpectedOutputs[0];
        RequireIdentity(output.ContractId, output.MediaType, metadata: false);
    }

    internal static int ForwardCount(EngineRequest request, string requestPath, int distinctInputs)
    {
        return ReadBoundedControlCount(
            request,
            requestPath,
            new SequenceControlSpec(
                ControlRole: ControlRole,
                ControlSchema: ControlSchema,
                CountField: "forward_count",
                MinimumCount: distinctInputs,
                MaximumCount: MaximumForwardCount,
                InvalidControlMessage: "forward control requires its schema and integer K <= N <= 4096."
            )
        );
    }

    internal static int SessionWorkLimit(EngineRequest request, string requestPath, int distinctInputs)
    {
        return ReadBoundedControlCount(
            request,
            requestPath,
            new SequenceControlSpec(
                ControlRole: ControlRole,
                ControlSchema: ControlSchema,
                CountField: "forward_count",
                MinimumCount: distinctInputs,
                MaximumCount: MaximumSessionWorkLimit,
                InvalidControlMessage: "forward session control requires its schema and integer K <= maximum <= 2147483647."
            )
        );
    }

    internal static int ReadBoundedControlCount(EngineRequest request, string requestPath, SequenceControlSpec spec)
    {
        ArtifactReference control = request.Inputs.Single(input => input.Name == spec.ControlRole);
        byte[] payload = ArtifactPath.ReadAuthenticatedMetadata(requestPath, control);
        string[] expectedFields = [.. new[] { spec.CountField, "schema" }.Order(StringComparer.Ordinal)];
        try
        {
            using JsonDocument document = JsonDocument.Parse(payload);
            JsonElement root = document.RootElement;
            RequireControlObject(root, expectedFields, spec.ControlSchema, spec.InvalidControlMessage);
            JsonElement countElement = root.GetProperty(spec.CountField);
            return
                countElement.ValueKind == JsonValueKind.Number
                && countElement.TryGetInt32(out int count)
                && count >= spec.MinimumCount
                && count <= spec.MaximumCount
                && payload.AsSpan().SequenceEqual(ProtocolJson.Canonicalize(payload))
                ? count
                : throw new ArgumentException(spec.InvalidControlMessage);
        }
        catch (JsonException error)
        {
            throw new ArgumentException("sequence control is not valid closed JSON.", error);
        }
    }

    private static void RequireControlObject(
        JsonElement root,
        string[] expectedFields,
        string controlSchema,
        string invalidControlMessage
    )
    {
        if (
            root.ValueKind != JsonValueKind.Object
            || !root.EnumerateObject().Select(field => field.Name).SequenceEqual(expectedFields)
            || root.GetProperty("schema").ValueKind != JsonValueKind.String
            || root.GetProperty("schema").GetString() != controlSchema
        )
        {
            throw new ArgumentException(invalidControlMessage);
        }
    }

    private static void RequireIdentity(string contract, string mediaType, bool metadata)
    {
        if (
            contract != (metadata ? ProtocolConstants.ContractId : "kamerton:tensorpack:1.0")
            || mediaType != (metadata ? "application/json" : "application/vnd.kamerton.tensorpack.v1")
        )
        {
            throw new ArgumentException("forward sequence source or result has an invalid artifact identity.");
        }
    }
}
