using System.Collections.Generic;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;

namespace Kamerton.OptimizerSupport.State;

/// <summary>Authenticates one complete immutable optimizer state against live authorities.</summary>
internal static class OptimizerStateAdmission<TPlan, TDescriptor, TPayload, TState, TPolicy>
    where TPlan : class, IReadOnlyList<TDescriptor>
    where TDescriptor : class, IParameterShape
    where TPayload : class, IReadOnlyList<OptimizerParameterMomentState>
    where TState : class, IOptimizerStateContents<TPayload>
    where TPolicy : struct, IOptimizerStatePolicy<TPlan, TDescriptor, TPayload, TState>
{
    internal static TState Authenticate(
        TPlan plan,
        OptimizerVariant expectedVariant,
        OptimizerParameterGenerationId expectedGenerationId,
        TState state
    )
    {
        OptimizerMomentStateAdmission.RequireAuthority<TDescriptor>(plan, expectedVariant, expectedGenerationId, state);
        RequirePayload(plan, expectedVariant, state.Payload);
        OptimizerMomentStateAdmission.RequireCohortAges(TPolicy.CountCohorts(plan), state.CohortAges);
        return state;
    }

    /// <summary>Deeply captures state only for immutable persistence record emission.</summary>
    internal static TState CaptureForRecordEmission(
        TPlan plan,
        OptimizerVariant expectedVariant,
        OptimizerParameterGenerationId expectedGenerationId,
        TState state
    )
    {
        TState authenticated = Authenticate(plan, expectedVariant, expectedGenerationId, state);
        OptimizerParameterMomentState[] entries = OptimizerMomentStateAdmission.CreateAuthenticatedEntries<
            TDescriptor,
            TPolicy
        >(plan, expectedVariant, authenticated.Payload);
        TPayload payload = TPolicy.CreatePayload(plan, expectedVariant, entries);
        UpdateCohortAgeState ages = OptimizerMomentStateAdmission.CaptureCohortAges(
            TPolicy.CountCohorts(plan),
            authenticated.CohortAges
        );
        return TPolicy.CreateAuthenticatedState(payload, ages, authenticated.ParameterGenerationId);
    }

    private static void RequirePayload(TPlan plan, OptimizerVariant expectedVariant, TPayload payload)
    {
        // The payload class matches the variant: Authenticate already required the payload's own
        // variant to equal the expected one, and each engine's payload classes fix their variant.
        OptimizerMomentStateAdmission.RequirePayloadCount(payload.Count, plan.Count);

        OptimizerMomentStateAdmission.RequirePayload<TDescriptor, TPolicy>(plan, expectedVariant, payload);
    }
}
