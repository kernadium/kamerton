using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;

namespace Kamerton.OptimizerSupport;

/// <summary>
/// The engine's authenticated optimizer-state class, as IOptimizerEngineBindings reaches it: the
/// factory that wraps captured payload, cohort ages and parameter generation.
/// </summary>
/// <typeparam name="TPayload">The engine's optimizer-state payload.</typeparam>
/// <typeparam name="TState">The engine's authenticated optimizer state itself.</typeparam>
internal interface IOptimizerEngineState<TPayload, TState>
    where TPayload : class
    where TState : class
{
    /// <summary>Wraps already authenticated contents; performs no capture or arithmetic.</summary>
    static abstract TState CreateAuthenticated(
        TPayload payload,
        UpdateCohortAgeState cohortAges,
        OptimizerParameterGenerationId parameterGenerationId
    );
}

/// <summary>The engine's compiled parameter-shape plan, as IOptimizerEngineBindings reaches it.</summary>
internal interface IOptimizerEnginePlan : IParameterPlan { }

/// <summary>The engine's authenticated parameter inventory, as IOptimizerEngineBindings reaches it.</summary>
/// <typeparam name="TPlan">The engine's parameter-shape plan.</typeparam>
/// <typeparam name="TInventory">The engine's parameter inventory itself.</typeparam>
internal interface IOptimizerEngineInventory<TPlan, TInventory>
    where TInventory : class
{
    /// <summary>The parameter generation the authenticated inventory holds.</summary>
    OptimizerParameterGenerationId GenerationId { get; }

    /// <summary>Refuses if the underlying live parameter source changed after authentication.</summary>
    void RequireUnchanged();

    /// <summary>Authenticates the live parameter source against the plan.</summary>
    static abstract TInventory Authenticate(TPlan parameterPlan, IOptimizerParameterSource source);
}

/// <summary>The engine's admitted update-cohort layout, as IOptimizerEngineBindings reaches it.</summary>
/// <typeparam name="TPlan">The engine's parameter-shape plan.</typeparam>
/// <typeparam name="TLayout">The engine's cohort layout itself.</typeparam>
internal interface IOptimizerEngineCohortLayout<TPlan, TLayout>
    where TLayout : class
{
    /// <summary>The number of residual blocks in the plan.</summary>
    int BlockCount { get; }

    /// <summary>The number of intermediate neurons in each block.</summary>
    ulong IntermediateWidth { get; }

    /// <summary>Admits the plan's update-cohort layout.</summary>
    static abstract TLayout Create(TPlan parameterPlan);

    /// <summary>
    /// The update-cohort ordinal of one intermediate neuron; throws ArgumentOutOfRangeException or
    /// OverflowException outside the plan.
    /// </summary>
    ulong GetIntermediateCohortOrdinal(int blockNumber, ulong intermediateIndex);
}
