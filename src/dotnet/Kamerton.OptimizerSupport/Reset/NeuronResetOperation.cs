using System;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.OptimizerSupport.State;

namespace Kamerton.OptimizerSupport.Reset;

/// <summary>
/// Builds one all-or-nothing parameter, state, ledger, and event reset candidate. This is the static
/// half of the reset policy interface: its type parameters and constraints are declared once, with
/// the engine steps it calls, in NeuronResetPolicy.cs. Engines call it as NeuronResetOperation.Apply
/// through the alias in their OptimizerSupportBindings.cs.
/// </summary>
internal partial interface INeuronResetOperationPolicy<
    TPlan,
    TDescriptor,
    TPayload,
    TState,
    TRequest,
    TLayout,
    TInventory,
    TPolicy
>
{
    internal static NeuronResetCandidate<TPlan, TState, TRequest, TLayout, TPolicy> Apply(
        TPlan parameterPlan,
        OptimizerConfiguration optimizerConfiguration,
        string configurationSha256,
        TRequest request,
        INeuronResetMaterialProvider materialProvider,
        IOptimizerParameterUpdateTransaction parameterTransaction
    )
    {
        ArgumentNullException.ThrowIfNull(parameterPlan);
        ArgumentNullException.ThrowIfNull(optimizerConfiguration);
        ArgumentNullException.ThrowIfNull(configurationSha256);
        ArgumentNullException.ThrowIfNull(request);
        ArgumentNullException.ThrowIfNull(materialProvider);
        ArgumentNullException.ThrowIfNull(parameterTransaction);
        try
        {
            return BuildCandidate(
                parameterPlan,
                optimizerConfiguration,
                configurationSha256,
                request,
                materialProvider,
                parameterTransaction
            );
        }
        catch (OutOfMemoryException error)
        {
            throw new OptimizerException("Neuron-reset candidate allocation failed before adoption.", error);
        }
    }

    private static NeuronResetCandidate<TPlan, TState, TRequest, TLayout, TPolicy> BuildCandidate(
        TPlan parameterPlan,
        OptimizerConfiguration optimizerConfiguration,
        string configurationSha256,
        TRequest request,
        INeuronResetMaterialProvider materialProvider,
        IOptimizerParameterUpdateTransaction parameterTransaction
    )
    {
        _ = OptimizerVariantContract.GetId(optimizerConfiguration.OptimizerVariant);
        NeuronResetRequestAuthentication<TPlan, TState, TRequest, TPolicy>.AuthenticateAuthorities(
            configurationSha256,
            request
        );
        TInventory currentParameters = TPolicy.AuthenticateParameterInventory(parameterPlan, request.ParameterSource);
        OptimizerParameterGenerationId currentGeneration = TPolicy.DescribeInventoryGeneration(currentParameters);
        RequireGeneration(currentGeneration, request.Authority.CurrentParameterGenerationId, "reset request");
        RequireGeneration(
            currentGeneration,
            parameterTransaction.SourceParameterGenerationId,
            "parameter update transaction"
        );
        TState currentState = OptimizerStateAdmission<TPlan, TDescriptor, TPayload, TState, TPolicy>.Authenticate(
            parameterPlan,
            optimizerConfiguration.OptimizerVariant,
            currentGeneration,
            request.OptimizerState
        );

        NeuronResetGenerationLedger<TPlan, TPolicy> priorLedger = NeuronResetRequestAuthentication<
            TPlan,
            TState,
            TRequest,
            TPolicy
        >.AuthenticateLedger(parameterPlan, request);
        NeuronResetGenerationLedger<TPlan, TPolicy> advancedLedger = priorLedger.Advance(
            parameterPlan,
            request.Authority.SelectedCoordinates
        );
        NeuronResetMaterialRequest materialRequest = CreateMaterialRequest(
            parameterPlan,
            request,
            currentGeneration,
            priorLedger,
            advancedLedger
        );
        TPolicy.AuthenticateMaterialRequest(parameterPlan, currentGeneration, materialRequest);
        NeuronResetMaterialResult materialResult = materialProvider.Materialize(materialRequest)
            ?? throw new OptimizerException("Reset material provider returned no result.");

        return TPolicy.CompleteCandidate(
            parameterPlan,
            optimizerConfiguration,
            request,
            currentParameters,
            currentState,
            advancedLedger,
            materialRequest,
            materialResult,
            parameterTransaction
        );
    }

    private static NeuronResetMaterialRequest CreateMaterialRequest(
        TPlan parameterPlan,
        TRequest request,
        OptimizerParameterGenerationId currentGeneration,
        NeuronResetGenerationLedger<TPlan, TPolicy> priorLedger,
        NeuronResetGenerationLedger<TPlan, TPolicy> advancedLedger
    )
    {
        TLayout layout = TPolicy.CreateCohortLayout(parameterPlan);
        NeuronResetSelection[] selections = new NeuronResetSelection[request.Authority.SelectedCoordinates.Count];
        for (int index = 0; index < selections.Length; index++)
        {
            NeuronCoordinate coordinate = request.Authority.SelectedCoordinates[index];
            (int blockNumber, int intermediateIndex) = coordinate;
            int priorGeneration = priorLedger.GetGenerationOrZero(coordinate);
            int nextGeneration = advancedLedger.GetGenerationOrZero(coordinate);
            if (nextGeneration != checked(priorGeneration + 1))
            {
                throw new OptimizerException("Reset generation must be authenticated prior generation plus one.");
            }

            selections[index] = new NeuronResetSelection(
                blockNumber,
                intermediateIndex,
                TPolicy.GetIntermediateCohortOrdinal(layout, blockNumber, checked((ulong)intermediateIndex)),
                nextGeneration
            );
        }

        return new NeuronResetMaterialRequest(
            request.Authority.ConfigurationIdentity,
            request.Authority.ConfigurationSha256,
            currentGeneration,
            request.Authority.ParameterSeedIdentity,
            request.Authority.InitializationEventIdentitySha256,
            selections,
            request.Authority.PrngSemanticsId
        );
    }

    private static void RequireGeneration(
        OptimizerParameterGenerationId expected,
        OptimizerParameterGenerationId observed,
        string sourceRole
    )
    {
        if (observed is null || !expected.Equals(observed))
        {
            throw new OptimizerException($"The {sourceRole} generation does not match current parameters.");
        }
    }
}
