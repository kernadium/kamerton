using System.Collections.Generic;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.Optimizer.State;
using Kamerton.OptimizerSupport;
using Kamerton.OptimizerSupport.Reset;

namespace Kamerton.Educational.Optimizer.Reset;

/// <summary>Completes and authenticates every private member of one reset candidate.</summary>
internal sealed class NeuronResetCandidateCompletion
    : INeuronResetEngineCandidateCompletion<
        ParameterShapePlan,
        OptimizerState,
        NeuronResetRequest,
        OptimizerCohortLayout,
        OptimizerParameterInventory,
        OptimizerStatePolicy
    >
{
    public static NeuronResetCandidate Build(
        ParameterShapePlan parameterPlan,
        OptimizerConfiguration optimizerConfiguration,
        NeuronResetRequest request,
        OptimizerParameterInventory currentParameters,
        OptimizerState currentState,
        NeuronResetGenerationLedger advancedLedger,
        IReadOnlyList<AuthenticatedNeuronResetSlice> slices,
        IOptimizerParameterUpdateTransaction parameterTransaction
    )
    {
        (OptimizerStatePayload nextPayload, UpdateCohortAgeState nextAges) = NeuronResetTransition.Apply(
            parameterPlan,
            currentParameters,
            currentState,
            slices,
            parameterTransaction
        );
        return NeuronResetCandidateCompletion<
            ParameterShapePlan,
            ParameterShapeDescriptor,
            OptimizerStatePayload,
            OptimizerState,
            NeuronResetRequest,
            OptimizerCohortLayout,
            OptimizerParameterInventory,
            OptimizerStatePolicy
        >.Complete(
            parameterPlan,
            optimizerConfiguration,
            request,
            currentParameters,
            currentState,
            advancedLedger,
            slices,
            parameterTransaction,
            nextPayload,
            nextAges
        );
    }
}
