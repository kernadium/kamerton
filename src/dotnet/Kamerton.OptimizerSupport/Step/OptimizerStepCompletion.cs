using System.Collections.Generic;
using Kamerton.Contracts.Configuration;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.OptimizerSupport.Inventory;
using Kamerton.OptimizerSupport.State;

namespace Kamerton.OptimizerSupport.Step;

/// <summary>One common private candidate closure; no update law or adoption lives here.</summary>
internal static class OptimizerStepCompletion<TPayload, TState, TPolicy>
    where TPayload : class, IReadOnlyList<OptimizerParameterMomentState>
    where TState : class, IOptimizerStateContents<TPayload>, IOptimizerEngineState<TPayload, TState>
    where TPolicy : struct, IOptimizerStatePolicy<ParameterShapePlan, ParameterShapeDescriptor, TPayload, TState>
{
    internal static OptimizerStepCandidate<TState> Complete(
        ParameterShapePlan plan,
        OptimizerVariant variant,
        AdmittedStep<TPayload, TState, TPolicy> step,
        TPayload payload,
        UpdateCohortAgeState ages
    )
    {
        step.Parameters.RequireUnchanged();
        step.Gradients.RequireUnchanged();
        IOptimizerParameterSource source = step.Transaction.Complete()
            ?? throw new OptimizerException("Parameter update transaction returned no candidate.");
        OptimizerParameterInventory parameters = OptimizerParameterInventory.Authenticate(plan, source);
        TState state = TState.CreateAuthenticated(payload, ages, parameters.GenerationId);
        TState authenticated = OptimizerStateAdmission<
            ParameterShapePlan,
            ParameterShapeDescriptor,
            TPayload,
            TState,
            TPolicy
        >.Authenticate(plan, variant, parameters.GenerationId, state);
        parameters.RequireUnchanged();
        return new OptimizerStepCandidate<TState>(source, authenticated);
    }
}
