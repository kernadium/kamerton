using System.Collections.Generic;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;

namespace Kamerton.OptimizerSupport.State;

/// <summary>
/// Engine-owned rules the shared optimizer-state persistence calls, beyond the state and ledger
/// rules: the model configuration the engine compiled its parameter plan from, and the
/// authentication of the live parameters through the engine's own parameter inventory.
/// </summary>
/// <typeparam name="TPlan">The engine's parameter-shape plan.</typeparam>
/// <typeparam name="TDescriptor">The engine's parameter-shape descriptor.</typeparam>
/// <typeparam name="TPayload">The engine's optimizer-state payload.</typeparam>
/// <typeparam name="TState">The engine's authenticated optimizer state.</typeparam>
internal interface IOptimizerStatePersistencePolicy<TPlan, TDescriptor, TPayload, TState>
    : IOptimizerStatePolicy<TPlan, TDescriptor, TPayload, TState>,
        INeuronResetGenerationLedgerPolicy<TPlan>
    where TPlan : class, IReadOnlyList<TDescriptor>
    where TDescriptor : class, IParameterShape
    where TPayload : class, IReadOnlyList<OptimizerParameterMomentState>
    where TState : class, IOptimizerStateContents<TPayload>
{
    /// <summary>The model configuration the parameter plan was compiled from.</summary>
    static abstract ModelConfiguration DescribeModel(TPlan parameterPlan);

    /// <summary>
    /// Authenticates the live parameter source against the plan through the engine's parameter
    /// inventory and returns the authenticated parameter generation.
    /// </summary>
    static abstract OptimizerParameterGenerationId AuthenticateParameters(
        TPlan parameterPlan,
        IOptimizerParameterSource parameterSource
    );
}
