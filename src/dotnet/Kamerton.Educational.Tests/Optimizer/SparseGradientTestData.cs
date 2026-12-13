using System.Collections.Generic;
using Kamerton.Contracts.Semantics;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Engine;
using Kamerton.Educational.Engine.Parameter;

namespace Kamerton.Educational.Tests.Optimizer;

/// <summary>Builds complete zero gradients with one selected lane of the first Educational parameter.</summary>
internal static class SparseGradientTestData
{
    internal static GradientRegistry FirstParameter(
        ParameterRegistry parameters,
        int gradientElement,
        float gradientValue
    )
    {
        List<GradientRegistryCandidate> candidates = [with(parameters.Count)];
        for (int parameterIndex = 0; parameterIndex < parameters.Count; parameterIndex++)
        {
            ParameterRegistryEntry parameter = parameters[parameterIndex];
            float[] values = new float[checked((int)parameter.Tensor.Shape.ElementCount)];
            if (parameterIndex == 0)
            {
                values[gradientElement] = gradientValue;
            }

            candidates.Add(
                new GradientRegistryCandidate(
                    parameter.Name,
                    TensorView.AdmitContiguous(values, parameter.Tensor.Shape, ElementDType.Binary32)
                )
            );
        }

        return GradientRegistry.Create(parameters, candidates);
    }
}
