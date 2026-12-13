using System;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Optimized.Optimizer.Cohort;
using Kamerton.OptimizerSupport;
using Kamerton.OptimizerSupport.Inventory;
using Kamerton.OptimizerSupport.State;

namespace Kamerton.Optimized.Optimizer.State;

/// <summary>Atomically constructs fresh OPT-STATE-001 state from authenticated parameters.</summary>
internal static class OptimizerStateFactory
{
    internal static OptimizerState Create(
        OptimizerConfiguration optimizerConfiguration,
        ParameterShapePlan parameterPlan,
        IOptimizerParameterSource parameterSource
    )
    {
        ArgumentNullException.ThrowIfNull(optimizerConfiguration);
        ArgumentNullException.ThrowIfNull(parameterPlan);
        ArgumentNullException.ThrowIfNull(parameterSource);
        try
        {
            ulong cohortCount = OptimizerCohortLayout.Create(parameterPlan).CohortCount;
            OptimizerMomentStorageKind[] storagePlan = OptimizerStateFactorySupport.PreflightMomentAllocations<
                ParameterShapeDescriptor,
                OptimizerParameterSemantics
            >(optimizerConfiguration.OptimizerVariant, parameterPlan, cohortCount);
            OptimizerParameterInventory inventory = OptimizerParameterInventory.Authenticate(
                parameterPlan,
                parameterSource
            );
            OptimizerParameterMomentState[] entries = OptimizerStateFactorySupport.CreateFreshMomentEntries(
                parameterPlan,
                storagePlan
            );
            OptimizerStatePayload payload = OptimizerStatePolicy.CreatePayload(
                parameterPlan,
                optimizerConfiguration.OptimizerVariant,
                entries
            );
            UpdateCohortAgeState cohortAges = UpdateCohortAgeState.CreateFresh(cohortCount);
            return OptimizerState.CreateFresh(payload, cohortAges, inventory.GenerationId);
        }
        catch (OutOfMemoryException error)
        {
            throw new OptimizerException("Optimizer state candidate allocation failed.", error);
        }
    }
}
