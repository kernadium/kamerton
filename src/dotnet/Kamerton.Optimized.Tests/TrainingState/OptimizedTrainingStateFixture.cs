using System;
using System.Collections.Generic;
using System.Linq;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Engine;
using Kamerton.Optimized.Engine.Parameter;
using Kamerton.Optimized.Optimizer;
using Kamerton.Optimized.Optimizer.Cohort;
using Kamerton.Optimized.Optimizer.State;
using Kamerton.Optimized.Runner.Optimizer;
using Kamerton.Optimized.Tests.Executions;
using Kamerton.Optimized.Tests.Graph;
using FloatTensor = Kamerton.Optimized.Kernels.FloatTensor<float>;
using OptimizedTrainingState = Kamerton.Optimized.Runner.Training.OptimizedTrainingState<float>;

namespace Kamerton.Optimized.Tests.TrainingState;

/// <summary>
/// The training-state tests' fixture: a fresh state over the known graph values or all ones, the all-active freeze
/// selection, one nonzero gradient element and a parameter's current values.
/// </summary>
internal static class OptimizedTrainingStateFixture
{
    internal static OptimizedTrainingState CreateState(ConfigurationRecord configuration, bool allOnes = false)
    {
        OptimizedParameterRegistry parameters = OptimizedGraphTestContext
            .CreateGraphEngine(configuration, descriptor =>
                allOnes
                    ? [.. Enumerable.Repeat(1.0F, checked((int)descriptor.Shape.ElementCount))]
                    : OptimizedGraphTestContext.ValuesFor(descriptor)
            )
            .Parameters;
        OptimizerState state = OptimizerStateFactory.Create(
            configuration.OptimizerConfiguration!,
            ParameterShapePlan.Create(configuration.ModelConfiguration),
            new OptimizerParameterSourceAdapter(parameters)
        );
        return OptimizedExecutionTestContext.State<float>(configuration, parameters, state);
    }

    internal static FreezeSelection Active(ConfigurationRecord configuration)
    {
        return FreezeSelection.Create(
            OptimizerCohortLayout.Create(ParameterShapePlan.Create(configuration.ModelConfiguration)),
            []
        );
    }

    internal static OptimizedGradientRegistry Gradients(OptimizedParameterRegistry parameters)
    {
        Dictionary<string, FloatTensor> tensors = [with(StringComparer.Ordinal)];
        for (int index = 0; index < parameters.Count; index++)
        {
            float[] values = new float[checked((int)parameters[index].Tensor.Descriptor.Shape.ElementCount)];
            if (index == 0)
            {
                values[0] = 0.5F;
            }

            tensors.Add(
                parameters[index].Name.CanonicalName,
                FloatTensor.Create(values, parameters[index].Tensor.Descriptor.Shape)
            );
        }

        return OptimizedGradientRegistry.Create(parameters, tensors);
    }

    internal static float[] Values(OptimizedParameterRegistry registry, int index)
    {
        return registry[index].Tensor.BindDirectBinary32("test parameters").Values.ToArray();
    }
}
