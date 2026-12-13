using System.Collections.Generic;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;

namespace Kamerton.OptimizerSupport;

/// <summary>Borrowed immutable payload and cohort ages; the engine owns the state object.</summary>
internal interface IOptimizerStateContents<TPayload> : IOptimizerStateAuthority
    where TPayload : class, IReadOnlyList<OptimizerParameterMomentState>
{
    TPayload Payload { get; }

    UpdateCohortAgeState CohortAges { get; }
}

/// <summary>
/// Engine-owned rules the shared optimizer-state record layout and resource bounds call: the
/// role-derived moment storage and the update-cohort count. The resource bounds measure one
/// residual block's records and repeat them, so GetMomentStorageKind must give every residual
/// block the same storage kinds; both engines derive the kind from the descriptor's kind and
/// shape, which repeat in every block.
/// </summary>
internal interface IOptimizerStateLayoutPolicy<TPlan, TDescriptor> : IOptimizerMomentStoragePolicy<TDescriptor>
    where TPlan : class, IReadOnlyList<TDescriptor>
    where TDescriptor : class, IParameterShape
{
    static abstract ulong CountCohorts(TPlan parameterPlan);
}

/// <summary>
/// Engine-owned rules the shared optimizer-state admission and record encoding call, beyond the
/// layout rules: the payload and state classes.
/// </summary>
internal interface IOptimizerStatePolicy<TPlan, TDescriptor, TPayload, TState>
    : IOptimizerStateLayoutPolicy<TPlan, TDescriptor>
    where TPlan : class, IReadOnlyList<TDescriptor>
    where TDescriptor : class, IParameterShape
    where TPayload : class, IReadOnlyList<OptimizerParameterMomentState>
    where TState : class, IOptimizerStateContents<TPayload>
{
    static abstract TPayload CreatePayload(
        TPlan parameterPlan,
        OptimizerVariant optimizerVariant,
        OptimizerParameterMomentState[] entries
    );

    static abstract TState CreateAuthenticatedState(
        TPayload payload,
        UpdateCohortAgeState cohortAges,
        OptimizerParameterGenerationId parameterGenerationId
    );
}
