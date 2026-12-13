using System;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace Kamerton.Contracts.V1;

/// <summary>A proven boolean answer or an explicit absence of proof, never an inferred negative.</summary>
[JsonConverter(typeof(CapabilityAnswerJsonConverter))]
public readonly record struct CapabilityAnswer
{
    private readonly bool? observedValue;

    private CapabilityAnswer(bool value)
    {
        observedValue = value;
    }

    /// <summary>Gets the answer used when this question has no available proof.</summary>
    public static CapabilityAnswer NotClaimed => default;

    /// <summary>Gets whether the answer carries no boolean proof.</summary>
    public bool IsNotClaimed => observedValue is null;

    /// <summary>Gets whether the answer is a proven positive.</summary>
    public bool IsTrue => observedValue is true;

    /// <summary>Gets whether the answer is a proven scoped negative.</summary>
    public bool IsFalse => observedValue is false;

    /// <summary>Captures an explicitly observed boolean without interpreting missing proof.</summary>
    public static implicit operator CapabilityAnswer(bool value)
    {
        return FromBoolean(value);
    }

    /// <summary>Captures an explicitly observed boolean answer.</summary>
    public static CapabilityAnswer FromBoolean(bool value)
    {
        return new(value);
    }

    /// <summary>Returns a proven boolean, refusing to turn missing proof into false.</summary>
    public bool RequireBoolean()
    {
        return observedValue
            ?? throw new InvalidOperationException(
                "not_claimed cannot supply a boolean predicate or capability refusal."
            );
    }
}

/// <summary>Reads and writes only JSON booleans and the exact not_claimed spelling.</summary>
public sealed class CapabilityAnswerJsonConverter : JsonConverter<CapabilityAnswer>
{
    /// <inheritdoc />
    public override CapabilityAnswer Read(ref Utf8JsonReader reader, Type typeToConvert, JsonSerializerOptions options)
    {
        return reader.TokenType switch
        {
            JsonTokenType.True => true,
            JsonTokenType.False => false,
            JsonTokenType.String when reader.GetString() == "not_claimed" => CapabilityAnswer.NotClaimed,
            _ => throw new JsonException("Capability answer must be a boolean or literal not_claimed."),
        };
    }

    /// <inheritdoc />
    public override void Write(Utf8JsonWriter writer, CapabilityAnswer value, JsonSerializerOptions options)
    {
        if (value.IsNotClaimed)
        {
            writer.WriteStringValue("not_claimed");
        }
        else
        {
            writer.WriteBooleanValue(value.RequireBoolean());
        }
    }
}
