using System;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Optimized.Engine.Parameter;
using Kamerton.Optimized.Optimizer.Cohort;
using Kamerton.OptimizerSupport.Reset;

namespace Kamerton.Optimized.Runner.Reset;

/// <summary>
/// Authenticates direct reset slices; historical events after optimizer updates are not current material.
/// </summary>
internal static class OptimizedResetParameterMaterial
{
    internal static void Require(
        ModelConfiguration model,
        NeuronResetEvent reset,
        OptimizedParameterRegistry parameters
    )
    {
        ParameterShapePlan plan = ParameterShapePlan.Create(model);
        OptimizerCohortLayout layout = OptimizerCohortLayout.Create(plan);
        NeuronResetDirectMaterial.Require(model, reset, plan, new DirectMaterialHost(layout, parameters));
    }

    private sealed class DirectMaterialHost(OptimizerCohortLayout layout, OptimizedParameterRegistry parameters)
        : INeuronResetDirectMaterialHost
    {
        public ulong GetExpectedCohortOrdinal(int blockNumber, ulong intermediateIndex)
        {
            return layout.GetIntermediateCohortOrdinal(blockNumber, intermediateIndex);
        }

        public ReadOnlySpan<float> ReadParameterValues(ParameterName parameter, string role)
        {
            return parameters.Get(parameter.CanonicalName).BindDirect<float>(role).Values;
        }
    }
}
