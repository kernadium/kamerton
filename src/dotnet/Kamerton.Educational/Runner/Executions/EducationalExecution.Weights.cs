using System;
using System.Collections.Generic;
using Kamerton.Educational.DataType;

namespace Kamerton.Educational.Runner.Executions;

public sealed partial class EducationalExecution
{
    /// <summary>
    /// Atomically replaces a graph-only owner's complete FP32 primary generation and prepared compute storage.
    /// </summary>
    /// <remarks>Training owners use their ordinary steps or complete checkpoint adoption instead.</remarks>
    /// <param name="parameters">Complete canonical-name FP32 tensors, captured independently before adoption.</param>
    public void AdoptGraphWeights(IReadOnlyDictionary<string, TensorView> parameters)
    {
        lock (operationLock)
        {
            if (training is not null)
            {
                throw new InvalidOperationException(
                    "Training weights require complete state adoption, not graph-only replacement."
                );
            }
            EducationalExecution candidate = CreateGraph(ModelConfiguration, ExecutionConfiguration, parameters);
            graphParameters!.InvalidateActivationCaches();
            graphParameters = candidate.graphParameters;
            computeParameters = candidate.computeParameters;
            GraphInitializationRecord = null;
            latestForward = null;
        }
    }
}
