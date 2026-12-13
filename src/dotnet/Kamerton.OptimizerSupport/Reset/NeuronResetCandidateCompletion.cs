using System.Collections.Generic;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.OptimizerSupport.State;

namespace Kamerton.OptimizerSupport.Reset;

/// <summary>
/// Shared post-transition completion and authentication of one all-or-nothing reset candidate
/// once the engine-owned numerical transition has produced the next payload and cohort ages.
/// </summary>
internal static class NeuronResetCandidateCompletion<
    TPlan,
    TDescriptor,
    TPayload,
    TState,
    TRequest,
    TLayout,
    TInventory,
    TPolicy
>
    where TPlan : class, IReadOnlyList<TDescriptor>
    where TDescriptor : class, IParameterShape
    where TPayload : class, IReadOnlyList<OptimizerParameterMomentState>
    where TState : class, IOptimizerStateContents<TPayload>
    where TRequest : class, INeuronResetRequest<TState>
    where TLayout : class
    where TInventory : class, IOptimizerEngineInventory<TPlan, TInventory>
    where TPolicy : struct,
        INeuronResetOperationPolicy<TPlan, TDescriptor, TPayload, TState, TRequest, TLayout, TInventory, TPolicy>
{
    internal static NeuronResetCandidate<TPlan, TState, TRequest, TLayout, TPolicy> Complete(
        TPlan parameterPlan,
        OptimizerConfiguration optimizerConfiguration,
        TRequest request,
        TInventory currentParameters,
        TState currentState,
        NeuronResetGenerationLedger<TPlan, TPolicy> advancedLedger,
        IReadOnlyList<AuthenticatedNeuronResetSlice> slices,
        IOptimizerParameterUpdateTransaction parameterTransaction,
        TPayload nextPayload,
        UpdateCohortAgeState nextAges
    )
    {
        if (nextAges.UpdateCount != currentState.CohortAges.UpdateCount)
        {
            throw new OptimizerException("Neuron reset must not advance update_count.");
        }

        currentParameters.RequireUnchanged();
        advancedLedger.Validate(parameterPlan);
        byte[] nextLedgerPayload = NeuronResetGenerationLedgerCodec<TPlan, TPolicy>.Encode(
            parameterPlan,
            advancedLedger
        );
        string nextLedgerSha256 = NeuronResetGenerationLedgerCodec<TPlan, TPolicy>.Hash(nextLedgerPayload);
        NeuronResetEvent resetEvent = TPolicy.BindPostGeneration(
            NeuronResetEventAssembly.Create(parameterPlan, request.Authority, currentState, slices, nextLedgerSha256)
        );
        OptimizerParameterGenerationId resetGeneration = OptimizerParameterGenerationId.Parse(
            resetEvent.PostParameterGenerationId
        );
        IOptimizerParameterSource nextParameterSource = parameterTransaction.Complete(resetGeneration)
            ?? throw new OptimizerException("Parameter update transaction returned no candidate.");
        TState authenticatedNextState = AuthenticateNextState(
            parameterPlan,
            optimizerConfiguration.OptimizerVariant,
            currentParameters,
            nextParameterSource,
            resetGeneration,
            nextPayload,
            nextAges
        );
        byte[] eventPayload = NeuronResetEventCodec.Encode(resetEvent);
        string eventSha256 = NeuronResetEventCodec.Hash(eventPayload);
        return new NeuronResetCandidate<TPlan, TState, TRequest, TLayout, TPolicy>(
            parameterPlan,
            request,
            nextParameterSource,
            authenticatedNextState,
            advancedLedger,
            nextLedgerPayload,
            nextLedgerSha256,
            resetEvent,
            eventPayload,
            eventSha256
        );
    }

    private static TState AuthenticateNextState(
        TPlan parameterPlan,
        OptimizerVariant expectedVariant,
        TInventory currentParameters,
        IOptimizerParameterSource nextParameterSource,
        OptimizerParameterGenerationId resetGeneration,
        TPayload nextPayload,
        UpdateCohortAgeState nextAges
    )
    {
        TInventory nextParameters = TPolicy.AuthenticateParameterInventory(parameterPlan, nextParameterSource);
        if (
            nextParameters.GenerationId.Equals(currentParameters.GenerationId)
            || !nextParameters.GenerationId.Equals(resetGeneration)
        )
        {
            throw new OptimizerException("Neuron reset did not advance the parameter generation identity.");
        }

        TState nextState = TPolicy.CreateAuthenticatedState(nextPayload, nextAges, nextParameters.GenerationId);
        TState authenticatedNextState = OptimizerStateAdmission<
            TPlan,
            TDescriptor,
            TPayload,
            TState,
            TPolicy
        >.Authenticate(parameterPlan, expectedVariant, nextParameters.GenerationId, nextState);
        nextParameters.RequireUnchanged();
        return authenticatedNextState;
    }
}
