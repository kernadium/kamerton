using System;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Xunit;

namespace Kamerton.Educational.Tests.Capability;

/// <summary>Verifies the one current capability-answer wire union, without boolean coercion.</summary>
public sealed class CapabilityAnswerTests
{
    /// <summary>Proves all three answer variants retain their exact wire representation.</summary>
    /// <param name="json">One approved answer representation.</param>
    [Theory]
    [InlineData("true", Label = "proven-positive")]
    [InlineData("false", Label = "proven-negative")]
    [InlineData("\"not_claimed\"", Label = "missing-proof")]
    public void ShouldRoundTripExactAnswerWhenWireValueIsApproved(string json)
    {
        // Given: One of the three protocol answer values.
        // When: The same current converter parses and serializes it.
        CapabilityAnswer answer = JsonSerializer.Deserialize<CapabilityAnswer>(json);
        string serialized = JsonSerializer.Serialize(answer);

        // Then: No value becomes a different answer or a truthy string.
        Assert.Equal(json, serialized);
        Assert.Equal(json == "true", answer.IsTrue);
        Assert.Equal(json == "false", answer.IsFalse);
        Assert.Equal(json == "\"not_claimed\"", answer.IsNotClaimed);
    }

    /// <summary>Proves nulls, numeric values, containers and alternative strings are not answers.</summary>
    /// <param name="json">One forbidden answer representation.</param>
    [Theory]
    [InlineData("null", Label = "null")]
    [InlineData("0", Label = "number")]
    [InlineData("[]", Label = "array")]
    [InlineData("{}", Label = "object")]
    [InlineData("\"false\"", Label = "boolean-string")]
    [InlineData("\"unknown\"", Label = "other-string")]
    [InlineData("\"NOT_CLAIMED\"", Label = "wrong-case")]
    public void ShouldRejectAnswerWhenWireValueIsOutsideUnion(string json)
    {
        // Given: A value outside the exact protocol answer union.
        // When: The current converter parses it.
        void Parse()
        {
            _ = JsonSerializer.Deserialize<CapabilityAnswer>(json);
        }

        // Then: It is never silently interpreted as true, false or missing proof.
        Assert.Throws<JsonException>(Parse);
    }

    /// <summary>Proves missing proof can never be used as a boolean refusal predicate.</summary>
    [Fact]
    public void ShouldRefuseBooleanConversionWhenProofIsNotClaimed()
    {
        // Given: The absence of an observed boolean, including a default answer value.
        CapabilityAnswer answer = default;

        // When: A consumer asks for a boolean predicate.
        Func<bool> convert = answer.RequireBoolean;

        // Then: Absence is not a proven negative and conversion fails.
        Assert.True(answer.IsNotClaimed);
        Assert.False(answer.IsFalse);
        Assert.Throws<InvalidOperationException>(() => convert());
    }

    /// <summary>Proves predicate references and refusal payloads remain bool-only.</summary>
    /// <param name="surface">The boolean-only contract surface.</param>
    [Theory]
    [InlineData("reference", Label = "predicate-reference")]
    [InlineData("refusal", Label = "capability-refusal")]
    public void ShouldRejectUnknownPredicateWhenSurfaceRequiresBoolean(string surface)
    {
        // Given: A registered predicate id with an unknown value at a boolean-only surface.
        string predicateId = CapabilityRegistry.DotNetEducationalVectorInstructionRoutePresent.PredicateId;
        string json =
            surface == "reference"
                ? $"{{\"predicate_id\":\"{predicateId}\",\"predicate_value\":\"not_claimed\"}}"
                : $"{{\"reason_code\":\"vector_instruction_route_not_present\",\"explanation\":\"missing\",\"capability_predicate_id\":\"{predicateId}\",\"predicate_value\":\"not_claimed\"}}";

        // When: The relevant bool-only DTO parses the string value.
        void Parse()
        {
            if (surface == "reference")
            {
                _ = JsonSerializer.Deserialize<CapabilityPredicateReference>(json);
            }
            else
            {
                _ = JsonSerializer.Deserialize<CapabilityRefusal>(json);
            }
        }

        // Then: No unknown answer is promoted into refusal or fact-slot evidence.
        Assert.Throws<JsonException>(Parse);
    }
}
