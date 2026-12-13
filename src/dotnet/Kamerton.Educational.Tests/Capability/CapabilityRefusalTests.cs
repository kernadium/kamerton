using System;
using Kamerton.Contracts.V1;
using Xunit;

namespace Kamerton.Educational.Tests.Capability;

/// <summary>Verifies construction of predicate-bound capability refusals.</summary>
public sealed class CapabilityRefusalTests
{
    /// <summary>Verifies that a refusal requires its registration-owned reason.</summary>
    [Fact]
    public void ShouldRejectRefusalWhenReasonDoesNotMatchPredicateRegistration()
    {
        // Given: A registered predicate paired with a foreign refusal reason
        CapabilityPredicateRegistration registration = CapabilityRegistry.DotNetEducationalStrictScalarSemantics;

        // When: The refusal constructor binds the reason to the predicate
        void Act()
        {
            _ = new CapabilityRefusal(
                "foreign_reason",
                "The predicate evaluated false.",
                registration.PredicateId,
                false
            );
        }

        // Then: Construction rejects the mismatched reason
        Assert.Throws<ArgumentException>(Act);
    }

    /// <summary>Verifies that an unregistered predicate cannot authorize refusal.</summary>
    [Fact]
    public void ShouldRejectRefusalWhenPredicateIsNotRegistered()
    {
        // Given: An unregistered predicate identity
        // When: The refusal constructor resolves the predicate registration
        static void Act()
        {
            _ = new CapabilityRefusal("unknown_reason", "The predicate evaluated false.", "unknown.predicate", false);
        }

        // Then: Construction rejects the unregistered predicate
        Assert.Throws<ArgumentException>(Act);
    }

    /// <summary>Verifies that refusal prose and identities cannot be blank.</summary>
    /// <param name="reason">The reason-code value.</param>
    /// <param name="explanation">The explanation value.</param>
    /// <param name="predicateId">The predicate-identity value.</param>
    [Theory]
    [InlineData("", "explanation", "predicate", Label = "blank-reason")]
    [InlineData("reason", "", "predicate", Label = "blank-explanation")]
    [InlineData("reason", "explanation", "", Label = "blank-predicate")]
    public void ShouldRejectRefusalWhenRequiredTextIsBlank(string reason, string explanation, string predicateId)
    {
        // Given: A refusal with one blank required string
        // When: The refusal constructor validates its closed fields
        void Act()
        {
            _ = new CapabilityRefusal(reason, explanation, predicateId, false);
        }

        // Then: Construction rejects the incomplete refusal
        Assert.Throws<ArgumentException>(Act);
    }
}
