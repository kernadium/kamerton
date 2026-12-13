using System.Collections.Generic;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.OptimizerSupport.State;

namespace Kamerton.OptimizerSupport.Reset;

/// <summary>
/// The engine's own post-generation binding of a reset event, as IOptimizerEngineBindings reaches it.
/// </summary>
internal interface INeuronResetEngineEventBinding
{
    /// <summary>The event with its post-parameter generation set to the engine's own binding of the event.</summary>
    static abstract NeuronResetEvent BindPostGeneration(NeuronResetEvent resetEvent);
}

/// <summary>
/// The engine's own reset-material rules, which the shared NeuronResetMaterialAuthentication calls
/// between its common checks: the walk over a request's selections and the decoding of each slice.
/// </summary>
/// <typeparam name="TPlan">The engine's parameter-shape plan.</typeparam>
/// <typeparam name="TLayout">The engine's admitted update-cohort layout.</typeparam>
internal interface INeuronResetEngineMaterial<TPlan, TLayout>
{
    /// <summary>
    /// Refuses selections that are not sorted, unique, inside the plan and bound to their derived
    /// update-cohort ordinals and valid reset generations.
    /// </summary>
    static abstract void AuthenticateSelections(TLayout layout, IReadOnlyList<NeuronResetSelection> selections);

    /// <summary>The decoder of one authenticated result's slices against the plan's weights.</summary>
    static abstract INeuronResetSliceDecoder CreateSliceDecoder(TPlan parameterPlan);
}

/// <summary>One slice's three decoded tensors, before the shared authentication wraps them in a slice.</summary>
internal readonly record struct DecodedNeuronResetTensors(
    float[] UpProjectionRow,
    float[] GateProjectionRow,
    float[] DownProjectionColumn
);

/// <summary>An engine's decoder of the slices of one authenticated reset-material result.</summary>
internal interface INeuronResetSliceDecoder
{
    /// <summary>Authenticates one slice's three tensors against the plan and decodes them.</summary>
    DecodedNeuronResetTensors Decode(NeuronResetSelection selection, NeuronResetSliceMaterial material);
}

/// <summary>The engine's completion of a reset candidate, as IOptimizerEngineBindings reaches it.</summary>
/// <typeparam name="TPlan">The engine's parameter-shape plan.</typeparam>
/// <typeparam name="TState">The engine's authenticated optimizer state.</typeparam>
/// <typeparam name="TRequest">The engine's reset request.</typeparam>
/// <typeparam name="TLayout">The engine's admitted update-cohort layout.</typeparam>
/// <typeparam name="TInventory">The engine's authenticated parameter inventory.</typeparam>
/// <typeparam name="TPolicy">The engine policy, which closes the ledger and candidate types.</typeparam>
internal interface INeuronResetEngineCandidateCompletion<TPlan, TState, TRequest, TLayout, TInventory, TPolicy>
    where TPlan : class
    where TState : class, IOptimizerStateAuthority
    where TRequest : class, INeuronResetRequest<TState>
    where TLayout : class
    where TPolicy : struct, INeuronResetCandidatePolicy<TPlan, TLayout>
{
    /// <summary>Builds the all-or-nothing parameter, state, ledger and event candidate from decoded slices.</summary>
    static abstract NeuronResetCandidate<TPlan, TState, TRequest, TLayout, TPolicy> Build(
        TPlan parameterPlan,
        OptimizerConfiguration optimizerConfiguration,
        TRequest request,
        TInventory currentParameters,
        TState currentState,
        NeuronResetGenerationLedger<TPlan, TPolicy> advancedLedger,
        IReadOnlyList<AuthenticatedNeuronResetSlice> slices,
        IOptimizerParameterUpdateTransaction parameterTransaction
    );
}
