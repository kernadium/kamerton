using System;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Educational.Optimizer.AdamW;
using Kamerton.Educational.Optimizer.Muon;
using Kamerton.OptimizerSupport;
using Kamerton.OptimizerSupport.State;

namespace Kamerton.Educational.Optimizer.State;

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
            OptimizerCohortLayout cohortLayout = OptimizerCohortLayout.Create(parameterPlan);
            if (OptimizerVariantContract.IsMuon(optimizerConfiguration.OptimizerVariant))
            {
                OptimizerParameterInventory source = OptimizerParameterInventory.Authenticate(
                    parameterPlan,
                    parameterSource
                );
                return MuonStateStorage.CreateFresh(optimizerConfiguration, parameterPlan, source.GenerationId);
            }

            OptimizerMomentStorageKind[] storagePlan = OptimizerStateFactorySupport.PreflightMomentAllocations<
                ParameterShapeDescriptor,
                OptimizerParameterSemantics
            >(optimizerConfiguration.OptimizerVariant, parameterPlan, cohortLayout.CohortCount);
            OptimizerParameterInventory inventory = OptimizerParameterInventory.Authenticate(
                parameterPlan,
                parameterSource
            );
            OptimizerParameterMomentState[] entries = OptimizerStateFactorySupport.CreateFreshMomentEntries(
                parameterPlan,
                storagePlan
            );
            OptimizerStatePayload payload = AdamWVariant
                .From(optimizerConfiguration.OptimizerVariant)
                .CreatePayload(parameterPlan, entries);
            UpdateCohortAgeState cohortAges = UpdateCohortAgeState.CreateFresh(cohortLayout.CohortCount);
            return OptimizerState.CreateAuthenticated(payload, cohortAges, inventory.GenerationId);
        }
        catch (OutOfMemoryException error)
        {
            throw new OptimizerException("Optimizer state candidate allocation failed.", error);
        }
    }
}
