using System;
using System.Linq;
using System.Text;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.SnapshotArtifacts;

namespace Kamerton.RunnerSupport.Session;

/// <summary>Closed control objects under ordinary session byte, depth, node, array, and string bounds.</summary>
internal static class OrdinarySessionJson
{
    private const int MaximumNodes = 100_000;

    // 6 mandatory shared inputs + 2 optional metadata inputs + 1 sequence control, plus 2 inputs per cyclic pair.
    private const int SharedTrainingEnvelopeInputs = 6 + 2 + 1;
    private const int MaximumArrayItems = SharedTrainingEnvelopeInputs + (2 * CyclicTrainProducerReport.MaximumPairs);
    private const int MaximumStringCharacters = 1 << 20;
    internal const long MaximumSafeInteger = 9_007_199_254_740_991;

    internal static JsonElement Parse(byte[] payload)
    {
        if (!payload.AsSpan().SequenceEqual(ProtocolJson.Canonicalize(payload)))
        {
            throw new JsonException("Ordinary session control must be canonical UTF-8 JSON.");
        }
        using JsonDocument document = JsonDocument.Parse(payload);
        int nodes = 0;
        RequireBounds(document.RootElement, ref nodes);
        return document.RootElement.Clone();
    }

    internal static void RequireFields(JsonElement value, params string[] names)
    {
        if (
            value.ValueKind != JsonValueKind.Object
            || !value
                .EnumerateObject()
                .Select(property => property.Name)
                .SequenceEqual(names.Order(StringComparer.Ordinal))
        )
        {
            throw new JsonException("Ordinary session object has unknown or missing fields.");
        }
    }

    internal static long Integer(JsonElement value, long minimum, long maximum)
    {
        return
            value.ValueKind == JsonValueKind.Number
            && value.TryGetInt64(out long integer)
            && integer >= minimum
            && integer <= maximum
            ? integer
            : throw new JsonException("Ordinary session count or sequence is outside its exact integer domain.");
    }

    private static void RequireBounds(JsonElement value, ref int nodes)
    {
        AddNode(ref nodes);
        if (value.ValueKind == JsonValueKind.Object)
        {
            foreach (JsonProperty property in value.EnumerateObject())
            {
                AddNode(ref nodes);
                RequireStringBound(property.Name);
                RequireBounds(property.Value, ref nodes);
            }
        }
        else if (value.ValueKind == JsonValueKind.Array)
        {
            if (value.GetArrayLength() > MaximumArrayItems)
            {
                throw new JsonException("Ordinary session array exceeds the request item budget.");
            }
            foreach (JsonElement item in value.EnumerateArray())
            {
                RequireBounds(item, ref nodes);
            }
        }
        else if (value.ValueKind == JsonValueKind.String)
        {
            RequireStringBound(value.GetString()!);
        }
    }

    private static void AddNode(ref int nodes)
    {
        if (++nodes > MaximumNodes)
        {
            throw new JsonException("Ordinary session JSON exceeds the request node budget.");
        }
    }

    private static void RequireStringBound(string value)
    {
        int count = 0;
        foreach (Rune character in value.EnumerateRunes())
        {
            _ = character;
            if (++count > MaximumStringCharacters)
            {
                throw new JsonException("Ordinary session string exceeds the request character budget.");
            }
        }
    }
}
