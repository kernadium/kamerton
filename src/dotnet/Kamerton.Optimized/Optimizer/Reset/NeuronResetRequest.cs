using System;
using System.Collections.Generic;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Optimized.Optimizer.State;
using Kamerton.OptimizerSupport.Reset;

namespace Kamerton.Optimized.Optimizer.Reset;

/// <summary>Complete current state and external authorities for one neuron-reset action.</summary>
internal sealed class NeuronResetRequest : INeuronResetRequest<OptimizerState>
{
    internal NeuronResetRequest(
        IOptimizerParameterSource parameterSource,
        OptimizerState optimizerState,
        string configurationIdentity,
        string configurationSha256,
        OptimizerParameterGenerationId currentParameterGenerationId,
        string parameterSeedIdentity,
        IReadOnlyList<NeuronCoordinate>? selectedCoordinates,
        ReadOnlySpan<byte> generationLedgerPayload,
        string generationLedgerSha256,
        string initializationEventIdentitySha256,
        string actionIdentitySha256,
        string? policyIdentitySha256,
        string prngSemanticsId
    )
    {
        ParameterSource = parameterSource ?? throw new OptimizerException("Current parameter source is missing.");
        OptimizerState = optimizerState ?? throw new OptimizerException("Current optimizer state is missing.");
        Authority = new NeuronResetRequestAuthority(
            new ResetConfigurationInput(
                configurationIdentity,
                configurationSha256,
                currentParameterGenerationId,
                parameterSeedIdentity
            ),
            new ResetActionInput(selectedCoordinates, actionIdentitySha256, policyIdentitySha256, prngSemanticsId),
            new ResetLedgerInput(generationLedgerPayload, generationLedgerSha256, initializationEventIdentitySha256)
        );
    }

    internal NeuronResetRequestAuthority Authority { get; }

    internal OptimizerState OptimizerState { get; }

    internal IOptimizerParameterSource ParameterSource { get; }

    NeuronResetRequestAuthority INeuronResetRequest<OptimizerState>.Authority => Authority;

    OptimizerState INeuronResetRequest<OptimizerState>.OptimizerState => OptimizerState;

    IOptimizerParameterSource INeuronResetRequest<OptimizerState>.ParameterSource => ParameterSource;
}
