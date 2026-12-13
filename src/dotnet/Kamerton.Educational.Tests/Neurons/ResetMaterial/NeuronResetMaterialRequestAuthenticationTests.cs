using System;
using System.Collections.Generic;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Xunit;

namespace Kamerton.Educational.Tests.Neurons.ResetMaterial;

/// <summary>Verifies complete authentication of optimizer-derived reset-material requests.</summary>
public sealed class WhenANeuronResetMaterialRequestIsAuthenticated
{
    /// <summary>Verifies every external authority field remains closed and exact.</summary>
    /// <param name="mutation">The single request-authority mutation.</param>
    [Theory]
    [InlineData("configuration-identity", Label = "configuration-identity")]
    [InlineData("configuration-digest", Label = "configuration-digest")]
    [InlineData("parameter-generation", Label = "parameter-generation")]
    [InlineData("parameter-seed", Label = "parameter-seed")]
    [InlineData("lineage", Label = "initialization-lineage")]
    [InlineData("prng-empty", Label = "prng-empty")]
    [InlineData("prng-foreign", Label = "prng-foreign")]
    public void ShouldRejectRequestWhenAuthorityDiffers(string mutation)
    {
        // Given: one request with exactly one malformed or foreign authority
        NeuronResetMaterialTestContext context = NeuronResetMaterialTestContext.Create();
        NeuronResetMaterialRequest request = context.CreateRequest(
            configurationIdentity: mutation == "configuration-identity"
                ? "foreign-configuration"
                : NeuronResetMaterialContract.ConfigurationIdentity,
            configurationSha256: mutation == "configuration-digest" ? "bad" : new string('a', 64),
            generation: mutation == "parameter-generation"
                ? OptimizerParameterGenerationId.Parse(new string('d', 64))
                : context.Generation,
            parameterSeedIdentity: mutation == "parameter-seed" ? string.Empty : "0x0000000000000123",
            initializationLineageIdentitySha256: mutation == "lineage" ? "bad" : new string('b', 64),
            prngSemanticsId: mutation == "prng-empty" ? string.Empty
                : mutation == "prng-foreign" ? new string('f', 64)
                : NeuronResetMaterialContract.PrngSemanticsId
        );

        // When: the optimizer authenticates the request before calling a provider
        void Authenticate()
        {
            MaterialRequestAuthentication.Authenticate(context.Plan, context.Generation, request);
        }

        // Then: no provider call can consume the foreign authority
        Assert.Throws<OptimizerException>(Authenticate);
    }

    /// <summary>Verifies selected coordinates are nonempty, in-range, canonical, and derived.</summary>
    /// <param name="mutation">The selection-sequence mutation.</param>
    [Theory]
    [InlineData("empty", Label = "empty")]
    [InlineData("descending", Label = "descending")]
    [InlineData("duplicate", Label = "duplicate")]
    [InlineData("wrong-cohort", Label = "wrong-cohort")]
    [InlineData("outside-block", Label = "outside-block")]
    [InlineData("outside-intermediate", Label = "outside-intermediate")]
    public void ShouldRejectRequestWhenSelectionsAreNotCanonical(string mutation)
    {
        // Given: one request carrying a malformed selection sequence
        NeuronResetMaterialTestContext context = NeuronResetMaterialTestContext.Create();
        IReadOnlyList<NeuronResetSelection> selections = InvalidSelections(context, mutation);
        NeuronResetMaterialRequest request = context.CreateRequest(selections: selections);

        // When: coordinate and cohort authority are derived from the parameter plan
        void Authenticate()
        {
            MaterialRequestAuthentication.Authenticate(context.Plan, context.Generation, request);
        }

        // Then: no noncanonical selection reaches reset sampling
        Assert.Throws<OptimizerException>(Authenticate);
    }

    private static IReadOnlyList<NeuronResetSelection> InvalidSelections(
        NeuronResetMaterialTestContext context,
        string mutation
    )
    {
        NeuronResetSelection first = context.SelectionAt(0, 0);
        NeuronResetSelection second = context.SelectionAt(0, 1);
        return mutation switch
        {
            "empty" => [],
            "descending" => [second, first],
            "duplicate" => [first, first],
            "wrong-cohort" => [context.SelectionAt(0, 1, second.UpdateCohortOrdinal + 1UL)],
            "outside-block" => [new NeuronResetSelection(1, 0, 0UL, 1)],
            "outside-intermediate" => [new NeuronResetSelection(0, 3, 0UL, 1)],
            _ => throw new InvalidOperationException("Unknown reset-selection mutation."),
        };
    }
}
