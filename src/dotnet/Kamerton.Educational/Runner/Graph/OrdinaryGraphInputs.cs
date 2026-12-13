using System;
using System.Collections.Generic;
using System.Linq;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Engine.Parameter;
using Kamerton.Educational.Runner.Forward;
using Kamerton.RunnerSupport.Admission;

namespace Kamerton.Educational.Runner.Graph;

/// <summary>Parameters and batch authenticated before either ordinary graph operation reads its target.</summary>
internal readonly record struct OrdinaryGraphInputs(
    IReadOnlyDictionary<string, ArtifactReference> Artifacts,
    ParameterRegistry Parameters,
    TensorView Input
)
{
    internal static OrdinaryGraphInputs Read(
        RunnerInvocation invocation,
        EngineRequest request,
        ModelConfiguration model,
        WorkloadConfiguration workload
    )
    {
        Dictionary<string, ArtifactReference> artifacts = request.Inputs.ToDictionary(
            artifact => artifact.Name,
            StringComparer.Ordinal
        );
        ParameterRegistry parameters = GraphParameterInputs.Read(invocation, request, model);
        TensorView input = ForwardTensorInputs.ReadBatch(invocation.RequestPath, artifacts["input"], model, workload);
        return new OrdinaryGraphInputs(artifacts, parameters, input);
    }
}
