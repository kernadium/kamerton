using System;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Xunit;

namespace Kamerton.Educational.Tests.Protocol;

/// <summary>Verifies the closed protocol-error variants.</summary>
public sealed class WhenProtocolErrorIsConstructed
{
    /// <summary>Verifies that the unimplemented-operation variant names its reached route.</summary>
    /// <param name="reachedRoute">The invalid route value.</param>
    [Theory]
    [InlineData(null, Label = "null")]
    [InlineData("", Label = "empty")]
    [InlineData(" ", Label = "whitespace")]
    public void ShouldRequireReachedRouteWhenOperationIsNotImplemented(string? reachedRoute)
    {
        // Given: The operation-not-implemented reason and an invalid reached route
        // When: The closed protocol-error constructor validates the variant
        void Act()
        {
            _ = new ProtocolError(
                ProtocolConstants.OperationNotImplementedReasonCode,
                "The route is unfinished.",
                reachedRoute
            );
        }

        // Then: Construction rejects the incomplete diagnostic variant
        Assert.ThrowsAny<ArgumentException>(Act);
    }

    /// <summary>Verifies that ordinary errors cannot carry the variant-only route field.</summary>
    [Fact]
    public void ShouldRejectReachedRouteWhenReasonIsNotOperationNotImplemented()
    {
        // Given: An ordinary reason paired with a reached operation route
        // When: The closed protocol-error constructor validates the fields
        static void Act()
        {
            _ = new ProtocolError("ordinary_failure", "The operation failed.", "route");
        }

        // Then: Construction rejects the foreign variant field
        Assert.Throws<ArgumentException>(Act);
    }

    /// <summary>Verifies exact conditional JSON emission for both variants.</summary>
    [Fact]
    public void ShouldEmitReachedRouteOnlyWhenOperationIsNotImplemented()
    {
        // Given: One ordinary error and one unimplemented-operation error
        ProtocolError ordinary = new("ordinary_failure", "The operation failed.");
        ProtocolError unfinished = new(
            ProtocolConstants.OperationNotImplementedReasonCode,
            "The route is unfinished.",
            "dotnet_educational.selftest"
        );

        // When: The errors are serialized through their public wire contract
        JsonElement ordinaryJson = JsonSerializer.SerializeToElement(ordinary);
        JsonElement unfinishedJson = JsonSerializer.SerializeToElement(unfinished);

        // Then: Only the named diagnostic variant emits reached_route
        Assert.False(ordinaryJson.TryGetProperty("reached_route", out _));
        Assert.Equal("dotnet_educational.selftest", unfinishedJson.GetProperty("reached_route").GetString());
    }
}
