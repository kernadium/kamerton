using System.Collections.Generic;
using Kamerton.Contracts.Configuration;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.OptimizerSupport.Inventory;
using Kamerton.OptimizerSupport.State;

namespace Kamerton.OptimizerSupport.Step;

/// <summary>The complete authenticated sources and transaction of one private optimizer candidate.</summary>
internal sealed class AdmittedStep<TPayload, TState, TPolicy>
    where TPayload : class, IReadOnlyList<OptimizerParameterMomentState>
    where TState : class, IOptimizerStateContents<TPayload>
    where TPolicy : struct, IOptimizerStatePolicy<ParameterShapePlan, ParameterShapeDescriptor, TPayload, TState>
{
    private AdmittedStep(
        OptimizerParameterInventory parameters,
        OptimizerGradientInventory gradients,
        TState state,
        FreezeSelection freeze,
        IOptimizerParameterUpdateTransaction transaction
    )
    {
        Parameters = parameters;
        Gradients = gradients;
        State = state;
        Freeze = freeze;
        Transaction = transaction;
    }

    internal OptimizerParameterInventory Parameters { get; }
    internal OptimizerGradientInventory Gradients { get; }
    internal TState State { get; }
    internal FreezeSelection Freeze { get; }
    internal IOptimizerParameterUpdateTransaction Transaction { get; }

    internal static AdmittedStep<TPayload, TState, TPolicy> Authenticate(
        ParameterShapePlan parameterPlan,
        OptimizerVariant variant,
        OptimizerStepRequest<TState, FreezeSelection> request,
        IOptimizerParameterUpdateTransaction transaction
    )
    {
        OptimizerParameterInventory parameters = OptimizerParameterInventory.Authenticate(
            parameterPlan,
            request.ParameterSource
        );
        OptimizerGradientInventory gradients = OptimizerGradientInventory.Authenticate(
            parameterPlan,
            request.GradientSource
        );
        RequireGeneration(parameters.GenerationId, gradients.SourceParameterGenerationId, "gradient");
        RequireGeneration(
            parameters.GenerationId,
            transaction.SourceParameterGenerationId,
            "parameter update transaction"
        );
        TState state = OptimizerStateAdmission<
            ParameterShapePlan,
            ParameterShapeDescriptor,
            TPayload,
            TState,
            TPolicy
        >.Authenticate(parameterPlan, variant, parameters.GenerationId, request.OptimizerState);
        return new AdmittedStep<TPayload, TState, TPolicy>(
            parameters,
            gradients,
            state,
            request.FreezeSelection,
            transaction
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
            throw new OptimizerException($"The {sourceRole} source generation does not match current parameters.");
        }
    }
}
