using System;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Educational.Engine.Parameter;
using Kamerton.Educational.Optimizer;
using Kamerton.OptimizerSupport.Reset;

namespace Kamerton.Educational.Runner.Reset;

/// <summary>
/// Checks current slices only for a direct reset producer; historical events after optimizer updates are not current
/// material.
/// </summary>
internal static class ResetParameterMaterial
{
    internal static void Require(ModelConfiguration model, NeuronResetEvent reset, ParameterRegistry parameters)
    {
        ParameterShapePlan plan = ParameterShapePlan.Create(model);
        OptimizerCohortLayout layout = OptimizerCohortLayout.Create(plan);
        NeuronResetDirectMaterial.Require(model, reset, plan, new DirectMaterialHost(layout, parameters));
    }

    private sealed class DirectMaterialHost(OptimizerCohortLayout layout, ParameterRegistry parameters)
        : INeuronResetDirectMaterialHost
    {
        public ulong GetExpectedCohortOrdinal(int blockNumber, ulong intermediateIndex)
        {
            return layout.GetIntermediateCohortOrdinal(blockNumber, intermediateIndex);
        }

        public ReadOnlySpan<float> ReadParameterValues(ParameterName parameter, string role)
        {
            return parameters.GetTensor(parameter).GetReadOnlyStorage<float>();
        }
    }
}
