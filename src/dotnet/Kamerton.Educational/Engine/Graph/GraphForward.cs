using System;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Engine.ActivationCaches;
using Kamerton.Educational.Kernels;
using Kamerton.Educational.Kernels.NumericKernel;

namespace Kamerton.Educational.Engine.Graph;

/// <summary>One graph prediction and the exact cache authority required by its backward pass.</summary>
internal sealed record GraphForwardResult(TensorView Output, ActivationCache ActivationCache);

/// <summary>GRAPH-001 pre-RMSNorm residual SwiGLU forward orchestration.</summary>
internal static class GraphForward
{
    internal static GraphForwardResult Execute(
        ModelConfiguration configuration,
        WorkloadConfiguration workload,
        ComputeParameterRegistry parameters,
        TensorView input,
        string batchIdentity,
        ValidatedExecutionConfiguration executionConfiguration
    )
    {
        BatchIdentity checkedBatchIdentity = AdmitInput(
            configuration,
            workload,
            parameters,
            input,
            batchIdentity,
            executionConfiguration
        );
        ActivationRecorder recorder = new(parameters, workload, executionConfiguration, checkedBatchIdentity);
        ForwardPass pass = new(parameters, executionConfiguration, recorder);
        Predictions result = parameters.Model.Forward(input, pass);
        ActivationCache cache = recorder.Complete();
        parameters.RegisterActivationCache(cache);
        return new GraphForwardResult(result.Values, cache);
    }

    /// <summary>Runs the same graph without allocating or registering retained backward records.</summary>
    internal static TensorView Predict(
        ModelConfiguration configuration,
        WorkloadConfiguration workload,
        ComputeParameterRegistry parameters,
        TensorView input,
        string batchIdentity,
        ValidatedExecutionConfiguration executionConfiguration,
        Func<Model, TensorView, ForwardPass, TensorView>? evaluate = null
    )
    {
        _ = AdmitInput(configuration, workload, parameters, input, batchIdentity, executionConfiguration);
        ulong before = parameters.Model.CompletedProjectionCount;
        ForwardPass pass = new(parameters, executionConfiguration, NullForwardObserver.Instance);
        TensorView output = evaluate is null
            ? parameters.Model.Forward(input, pass).Values
            : evaluate(parameters.Model, input, pass);
        ulong expected = checked((ulong)((3 * configuration.BlockCount) + 2));
        if (parameters.Model.CompletedProjectionCount != checked(before + expected))
        {
            throw new InvalidOperationException(
                "Prediction must complete every educational neuron graph projection before returning output."
            );
        }
        return output;
    }

    /// <summary>
    /// Authenticates inputs without computing activations; also shared by the test-only arithmetic reference.
    /// </summary>
    internal static BatchIdentity AdmitInput(
        ModelConfiguration configuration,
        WorkloadConfiguration workload,
        ComputeParameterRegistry parameters,
        TensorView input,
        string batchIdentity,
        ValidatedExecutionConfiguration executionConfiguration
    )
    {
        ArgumentNullException.ThrowIfNull(configuration);
        ArgumentNullException.ThrowIfNull(workload);
        ArgumentNullException.ThrowIfNull(parameters);
        ArgumentNullException.ThrowIfNull(input);
        ArgumentNullException.ThrowIfNull(executionConfiguration);
        BatchIdentity checkedBatchIdentity = BatchIdentity.Parse(batchIdentity);
        parameters.RequireGraphBinding(configuration, executionConfiguration);
        RequireInput(configuration, workload, input);
        return checkedBatchIdentity;
    }

    private static void RequireInput(ModelConfiguration configuration, WorkloadConfiguration workload, TensorView input)
    {
        NumericKernelTensor.RequireRank(input, 2, "Graph input");
        if (input.Shape[0] != (ulong)workload.BatchSize || input.Shape[1] != (ulong)configuration.InputWidth)
        {
            throw new OperatorException(
                OperatorException.DimensionMismatch,
                "Graph input shape does not match the configuration."
            );
        }

        if (input.ElementDType != ElementDType.Binary32)
        {
            throw new OperatorException(
                OperatorException.UnsupportedSourceDType,
                "Graph input must use fp32 source storage before compute-mode round-in."
            );
        }
    }
}
