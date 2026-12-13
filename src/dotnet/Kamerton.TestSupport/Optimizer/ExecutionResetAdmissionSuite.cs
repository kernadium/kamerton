using System;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Xunit;

namespace Kamerton.TestSupport.Optimizer;

/// <summary>Shared reset-admission refusal theory exercising malformed selections and identities.</summary>
public abstract class ExecutionResetAdmissionSuite
{
    /// <summary>
    /// Malformed selection and caller-owned identities cannot consume previously valid native authority.
    /// </summary>
    [Theory]
    [InlineData("empty", Label = "empty-selection")]
    [InlineData("duplicate", Label = "duplicate-selection")]
    [InlineData("unsorted", Label = "unsorted-selection")]
    [InlineData("negative", Label = "negative-block")]
    [InlineData("block", Label = "block-outside-model")]
    [InlineData("intermediate", Label = "intermediate-outside-model")]
    [InlineData("action", Label = "invalid-action-identity")]
    [InlineData("policy", Label = "invalid-policy-identity")]
    public void ShouldPreserveStateCacheAndGradientsWhenResetAdmissionFails(string refusal)
    {
        // Given: A BF16 training owner, current gradients, and a later still-live forward cache.
        ResetAdmissionFixture fixture = CreateResetAdmissionFixture();
        string actionIdentity = refusal == "action" ? "invalid" : ValidActionIdentity;
        string? policyIdentity = refusal == "policy" ? "invalid" : null;

        // When: Existing reset admission rejects one malformed field.
        void AttemptReset()
        {
            NeuronCoordinate[] coordinates = refusal switch
            {
                "empty" => [],
                "duplicate" => [new NeuronCoordinate(0, 1), new NeuronCoordinate(0, 1)],
                "unsorted" => [new NeuronCoordinate(1, 0), new NeuronCoordinate(0, 1)],
                "negative" => [NeuronCoordinateAdmission.Read(-1, 0)],
                "block" => [new NeuronCoordinate(2, 0)],
                "intermediate" => [new NeuronCoordinate(0, 2)],
                _ => [new NeuronCoordinate(0, 1)],
            };
            fixture.AttemptReset(coordinates, actionIdentity, policyIdentity);
        }

        _ = Assert.Throws<OptimizerException>(AttemptReset);

        // Then: The complete snapshot and both earlier authorities survive, and mutation guards are released.
        fixture.AssertPreserved();
    }

    internal abstract string ValidActionIdentity { get; }

    internal abstract ResetAdmissionFixture CreateResetAdmissionFixture();
}

/// <summary>Live training owner authorities captured before attempting one refused neuron reset.</summary>
internal sealed record ResetAdmissionFixture(
    Action<NeuronCoordinate[], string, string?> AttemptReset,
    Action AssertPreserved
);
