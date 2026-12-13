using System.Collections.Generic;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Educational.Optimizer.State;
using Xunit;

namespace Kamerton.Educational.Tests.Neurons.ResetOperations;

/// <summary>Verifies invalid reset authorities fail before provider or transaction work.</summary>
public sealed class WhenNeuronResetOperationPreflightIsInvalid
{
    /// <summary>
    /// Source/state guards still precede authority construction, including several simultaneous faults.
    /// </summary>
    /// <param name="missing">The first missing authority.</param>
    /// <param name="expected">The original exact refusal.</param>
    [Theory]
    [InlineData("parameter", "Current parameter source is missing.", Label = "source-before-state-and-config")]
    [InlineData("state", "Current optimizer state is missing.", Label = "state-before-config")]
    [InlineData("configuration", "Reset configuration identity is missing.", Label = "config-after-source-state")]
    public void ShouldPreserveConstructionOrderWhenSeveralRequestInputsAreMissing(string missing, string expected)
    {
        // Given: Valid engine state and raw default groups that are deliberately not admitted.
        NeuronResetOperationFixture fixture = NeuronResetOperationTestData.Create(
            OptimizerVariant.AdamW32,
            2,
            3,
            [new NeuronCoordinate(0, 1)]
        );
        // When: Request construction checks source/state before interpreting the invalid authority inputs.
        void Construct()
        {
            _ = new NeuronResetRequest(
                missing == "parameter" ? null! : fixture.Request.ParameterSource,
                missing is "parameter" or "state" ? null! : fixture.State,
                default,
                default,
                default
            );
        }
        OptimizerException error = Assert.Throws<OptimizerException>(Construct);
        // Then: A missing parameter source or state is reported before invalid authority inputs.
        Assert.Equal(expected, error.Message);
    }

    /// <summary>Verifies complete preflight ordering for independent authority failures.</summary>
    /// <param name="mutation">The invalid preflight authority.</param>
    [Theory]
    [InlineData("configuration", Label = "configuration-digest")]
    [InlineData("ledger", Label = "generation-ledger-digest")]
    [InlineData("selection", Label = "duplicate-selection")]
    [InlineData("state-generation", Label = "optimizer-state-generation")]
    [InlineData("request-generation", Label = "request-parameter-generation")]
    public void ShouldRefuseBeforeProviderOrWritesWhenPreflightAuthorityFails(string mutation)
    {
        // Given: One otherwise valid reset with exactly one invalid preflight authority
        NeuronResetOperationFixture fixture = NeuronResetOperationTestData.Create(
            OptimizerVariant.AdamW32,
            modelDim: 2,
            intermediateDim: 3,
            coordinates: [new NeuronCoordinate(0, 1)]
        );
        NeuronResetRequest request = MutateRequest(fixture, mutation);
        float[][] currentParameters = NeuronResetOperationAssertions.ParameterSnapshot(fixture.Parameters);
        float[] currentProducts = fixture.State.CohortAges.FirstBetaProduct.ToArray();
        byte[] currentLedger = request.Authority.GenerationLedgerPayload.ToArray();
        LateFailingNeuronResetTransaction transaction = new(fixture.Parameters, "throw-on-complete");
        NeuronResetCandidate? candidate = null;

        // When: The operation authenticates the complete request before materialization
        void Apply()
        {
            candidate = NeuronResetOperation.Apply(
                fixture.Plan,
                fixture.Optimizer,
                fixture.Configuration.ConfigurationSha256,
                request,
                fixture.Provider,
                transaction
            );
        }

        // Then: No provider call, private write, candidate, or input mutation occurs
        Assert.Throws<OptimizerException>(Apply);
        Assert.Null(candidate);
        Assert.Equal(0, fixture.Provider.CallCount);
        Assert.Equal(0, transaction.WriteCount);
        NeuronResetOperationAssertions.AssertParameterSnapshot(fixture.Parameters, currentParameters);
        Assert.Equal(currentProducts, fixture.State.CohortAges.FirstBetaProduct.ToArray());
        Assert.Equal(currentLedger, request.Authority.GenerationLedgerPayload.ToArray());
        Assert.Equal(NeuronResetOperationTestData.UpdateCount, fixture.State.CohortAges.UpdateCount);
    }

    private static NeuronResetRequest MutateRequest(NeuronResetOperationFixture fixture, string mutation)
    {
        NeuronResetRequest source = fixture.Request;
        IReadOnlyList<NeuronCoordinate> coordinates =
            mutation == "selection"
                ? [new NeuronCoordinate(0, 1), new NeuronCoordinate(0, 1)]
                : source.Authority.SelectedCoordinates;
        OptimizerState state =
            mutation == "state-generation"
                ? OptimizerState.CreateAuthenticated(
                    source.OptimizerState.Payload,
                    source.OptimizerState.CohortAges,
                    OptimizerParameterGenerationId.Parse(new string('e', 64))
                )
                : source.OptimizerState;
        OptimizerParameterGenerationId generation =
            mutation == "request-generation"
                ? OptimizerParameterGenerationId.Parse(new string('0', 64))
                : source.Authority.CurrentParameterGenerationId;
        return new NeuronResetRequest(
            source.ParameterSource,
            state,
            new ResetConfigurationInput(
                source.Authority.ConfigurationIdentity,
                mutation == "configuration" ? new string('0', 64) : source.Authority.ConfigurationSha256,
                generation,
                source.Authority.ParameterSeedIdentity
            ),
            new ResetActionInput(
                coordinates,
                source.Authority.ActionIdentitySha256,
                source.Authority.PolicyIdentitySha256,
                source.Authority.PrngSemanticsId
            ),
            new ResetLedgerInput(
                source.Authority.GenerationLedgerPayload,
                mutation == "ledger" ? new string('0', 64) : source.Authority.GenerationLedgerSha256,
                source.Authority.InitializationEventIdentitySha256
            )
        );
    }
}
