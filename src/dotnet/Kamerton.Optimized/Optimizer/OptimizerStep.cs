using System;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Optimizer.Cohort;
using Kamerton.Optimized.Optimizer.Parameter;
using Kamerton.Optimized.Optimizer.State;
using Kamerton.OptimizerSupport;
using Kamerton.OptimizerSupport.Inventory;

namespace Kamerton.Optimized.Optimizer;

/// <summary>One complete private parameter-and-state result ready for a single adoption.</summary>
internal sealed class OptimizerStepCandidate : OptimizerStepCandidate<OptimizerState>
{
    internal OptimizerStepCandidate(IOptimizerParameterSource parameterSource, OptimizerState optimizerState)
        : base(parameterSource, optimizerState) { }
}

/// <summary>Builds one atomic AdamW parameter-and-state candidate through consumer-owned ports.</summary>
internal static class OptimizerStep
{
    /// <summary>Applies one AdamW step to every parameter and returns the private candidate.</summary>
    /// <param name="parameterPlan">The parameters and their shapes.</param>
    /// <param name="optimizerConfiguration">The authenticated optimizer configuration.</param>
    /// <param name="request">The generation-bound parameters, gradients, state and freeze selection.</param>
    /// <param name="parameterUpdateTransaction">The transaction that receives the updated parameter blocks.</param>
    /// <param name="workerCount">
    /// The workers a streaming transition may use at once; the engine's default, one per physical core among the
    /// allowed CPUs, unless a test fixes it to show that the result does not depend on it.
    /// </param>
    internal static OptimizerStepCandidate Apply(
        ParameterShapePlan parameterPlan,
        OptimizerConfiguration optimizerConfiguration,
        OptimizerStepRequest request,
        IOptimizerParameterUpdateTransaction parameterUpdateTransaction,
        int? workerCount = null
    )
    {
        int workers = workerCount ?? ProcessorTopology.DefaultWorkerCount;
        ArgumentOutOfRangeException.ThrowIfLessThan(workers, 1);
        ArgumentNullException.ThrowIfNull(parameterPlan);
        ArgumentNullException.ThrowIfNull(optimizerConfiguration);
        ArgumentNullException.ThrowIfNull(request);
        ArgumentNullException.ThrowIfNull(parameterUpdateTransaction);
        try
        {
            _ = OptimizerVariantContract.GetId(optimizerConfiguration.OptimizerVariant);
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
                parameterUpdateTransaction.SourceParameterGenerationId,
                "parameter update transaction"
            );
            OptimizerState currentState = OptimizerStateAdmission.Authenticate(
                parameterPlan,
                optimizerConfiguration.OptimizerVariant,
                parameters.GenerationId,
                request.OptimizerState
            );
            OptimizerCohortLayout cohortLayout = OptimizerCohortLayout.Create(parameterPlan);
            UpdateCohortAgeState nextAges = UpdateCohortAgeTransition.Advance(
                cohortLayout,
                optimizerConfiguration,
                currentState.CohortAges,
                request.FreezeSelection
            );
            OptimizerStatePayload nextPayload = OptimizerParameterTransition.Apply(
                parameterPlan,
                cohortLayout,
                optimizerConfiguration,
                parameters,
                gradients,
                currentState,
                nextAges,
                request.FreezeSelection,
                parameterUpdateTransaction,
                workers
            );

            return CompleteCandidate(
                parameterPlan,
                optimizerConfiguration,
                parameters,
                gradients,
                nextPayload,
                nextAges,
                parameterUpdateTransaction
            );
        }
        catch (OutOfMemoryException error)
        {
            throw new OptimizerException("Optimizer-step candidate allocation failed before adoption.", error);
        }
    }

    /// <summary>
    /// Checks the sources stayed unchanged, then authenticates the new parameters and state together.
    /// </summary>
    private static OptimizerStepCandidate CompleteCandidate(
        ParameterShapePlan parameterPlan,
        OptimizerConfiguration optimizerConfiguration,
        OptimizerParameterInventory parameters,
        OptimizerGradientInventory gradients,
        OptimizerStatePayload nextPayload,
        UpdateCohortAgeState nextAges,
        IOptimizerParameterUpdateTransaction parameterUpdateTransaction
    )
    {
        parameters.RequireUnchanged();
        gradients.RequireUnchanged();
        IOptimizerParameterSource nextParameterSource = parameterUpdateTransaction.Complete()
            ?? throw new OptimizerException("Parameter update transaction returned no candidate.");
        OptimizerParameterInventory nextParameters = OptimizerParameterInventory.Authenticate(
            parameterPlan,
            nextParameterSource
        );
        if (nextParameters.GenerationId.Equals(parameters.GenerationId))
        {
            throw new OptimizerException("A successful optimizer transaction requires a fresh parameter generation.");
        }

        OptimizerState nextState = OptimizerState.CreateAuthenticated(
            nextPayload,
            nextAges,
            nextParameters.GenerationId
        );
        OptimizerState authenticatedNextState = OptimizerStateAdmission.Authenticate(
            parameterPlan,
            optimizerConfiguration.OptimizerVariant,
            nextParameters.GenerationId,
            nextState
        );
        nextParameters.RequireUnchanged();
        return new OptimizerStepCandidate(nextParameterSource, authenticatedNextState);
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
