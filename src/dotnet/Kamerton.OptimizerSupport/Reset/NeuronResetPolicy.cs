using System.Collections.Generic;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.OptimizerSupport.State;

namespace Kamerton.OptimizerSupport.Reset;

/// <summary>The engine's current state and external authorities for one neuron-reset action.</summary>
/// <typeparam name="TState">The engine's authenticated optimizer state.</typeparam>
internal interface INeuronResetRequest<TState>
    where TState : class
{
    NeuronResetRequestAuthority Authority { get; }

    TState OptimizerState { get; }

    IOptimizerParameterSource ParameterSource { get; }
}

/// <summary>
/// Engine-owned rules the shared reset candidate calls, beyond the ledger rules: the engine's
/// update-cohort ordinals and the engine's own post-generation binding of the reset event.
/// </summary>
/// <typeparam name="TPlan">The engine's parameter-shape plan.</typeparam>
/// <typeparam name="TLayout">The engine's admitted update-cohort layout.</typeparam>
internal interface INeuronResetCandidatePolicy<TPlan, TLayout> : INeuronResetGenerationLedgerPolicy<TPlan>
    where TPlan : class
    where TLayout : class
{
    /// <summary>The engine's admitted update-cohort layout of the plan.</summary>
    static abstract TLayout CreateCohortLayout(TPlan parameterPlan);

    /// <summary>
    /// The update-cohort ordinal of one intermediate neuron; throws ArgumentOutOfRangeException or
    /// OverflowException outside the plan.
    /// </summary>
    static abstract ulong GetIntermediateCohortOrdinal(TLayout layout, int blockNumber, ulong intermediateIndex);

    /// <summary>The event with its post-parameter generation set to the engine's own binding of the event.</summary>
    static abstract NeuronResetEvent BindPostGeneration(NeuronResetEvent resetEvent);
}

/// <summary>
/// Engine-owned steps the shared reset operation calls: the engine's parameter inventory, the check
/// of the material request it issues, and the completion of the candidate from the authenticated
/// material. The operation itself, Apply, is the static half of this interface in
/// NeuronResetOperation.cs, so the type parameters and their constraints are declared once, here.
/// </summary>
/// <typeparam name="TPlan">The engine's parameter-shape plan.</typeparam>
/// <typeparam name="TDescriptor">The engine's parameter-shape descriptor.</typeparam>
/// <typeparam name="TPayload">The engine's optimizer-state payload.</typeparam>
/// <typeparam name="TState">The engine's authenticated optimizer state.</typeparam>
/// <typeparam name="TRequest">The engine's reset request.</typeparam>
/// <typeparam name="TLayout">The engine's admitted update-cohort layout.</typeparam>
/// <typeparam name="TInventory">The engine's authenticated parameter inventory.</typeparam>
/// <typeparam name="TPolicy">The engine policy itself, which also closes the ledger and candidate types.</typeparam>
internal partial interface INeuronResetOperationPolicy<
    TPlan,
    TDescriptor,
    TPayload,
    TState,
    TRequest,
    TLayout,
    TInventory,
    TPolicy
> : IOptimizerStatePolicy<TPlan, TDescriptor, TPayload, TState>, INeuronResetCandidatePolicy<TPlan, TLayout>
    where TPlan : class, IReadOnlyList<TDescriptor>
    where TDescriptor : class, IParameterShape
    where TPayload : class, IReadOnlyList<OptimizerParameterMomentState>
    where TState : class, IOptimizerStateContents<TPayload>
    where TRequest : class, INeuronResetRequest<TState>
    where TLayout : class
    where TInventory : class
    where TPolicy : struct,
        INeuronResetOperationPolicy<TPlan, TDescriptor, TPayload, TState, TRequest, TLayout, TInventory, TPolicy>
{
    /// <summary>Authenticates the live parameter source against the plan through the engine's inventory.</summary>
    static abstract TInventory AuthenticateParameterInventory(
        TPlan parameterPlan,
        IOptimizerParameterSource parameterSource
    );

    /// <summary>The parameter generation the authenticated inventory holds.</summary>
    static abstract OptimizerParameterGenerationId DescribeInventoryGeneration(TInventory inventory);

    /// <summary>Refuses a material request that is not exactly the one the engine would issue.</summary>
    static abstract void AuthenticateMaterialRequest(
        TPlan parameterPlan,
        OptimizerParameterGenerationId currentParameterGenerationId,
        NeuronResetMaterialRequest materialRequest
    );

    /// <summary>Authenticates and decodes the provider's material, then completes the candidate.</summary>
    static abstract NeuronResetCandidate<TPlan, TState, TRequest, TLayout, TPolicy> CompleteCandidate(
        TPlan parameterPlan,
        OptimizerConfiguration optimizerConfiguration,
        TRequest request,
        TInventory currentParameters,
        TState currentState,
        NeuronResetGenerationLedger<TPlan, TPolicy> advancedLedger,
        NeuronResetMaterialRequest materialRequest,
        NeuronResetMaterialResult materialResult,
        IOptimizerParameterUpdateTransaction parameterTransaction
    );
}
