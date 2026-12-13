using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text.Json;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Engine.ActivationCaches;
using Kamerton.Educational.Runner.Executions;
using Kamerton.Educational.Runner.Forward;
using Kamerton.SnapshotArtifacts;
using Kamerton.SnapshotArtifacts.Selftest;
using Kamerton.TensorPack;

namespace Kamerton.Educational.Runner.Graph;

/// <summary>Executes the retained graph row through ordinary engine-owned graph, cache and backward paths.</summary>
internal static class GraphSelftestExecution
{
    internal static (SnapshotArtifactSource Forward, SnapshotArtifactSource Backward) Execute(
        RetainedSelftestCase fixture,
        ExecutionConfiguration route,
        Action? numericalStarted = null
    )
    {
        ConfigurationRecord configuration = ReadConfiguration(fixture, route);
        WorkloadConfiguration workload = configuration.WorkloadConfiguration
            ?? throw new JsonException("Graph selftest requires its retained workload.");
        ModelConfiguration model = configuration.ModelConfiguration;
        RetainedSelftestArtifact parameterArtifact = fixture.ReadTensorPack("initial_parameters");
        RetainedSelftestArtifact inputArtifact = fixture.ReadTensorPack("logical_input");
        RetainedSelftestArtifact targetArtifact = fixture.ReadTensorPack("logical_target");
        using Stream parameterSource = parameterArtifact.OpenRead();
        Dictionary<string, TensorView> parameters = ForwardTensorInputs.ReadParameters(
            parameterSource,
            parameterArtifact.ByteCount,
            parameterArtifact.Identity.Sha256,
            model
        );
        using Stream inputSource = inputArtifact.OpenRead();
        TensorView input = ForwardTensorInputs.ReadBatch(
            inputSource,
            inputArtifact.ByteCount,
            inputArtifact.Identity.Sha256,
            "input",
            model,
            workload
        );
        using Stream targetSource = targetArtifact.OpenRead();
        TensorView target = ForwardTensorInputs.ReadBatch(
            targetSource,
            targetArtifact.ByteCount,
            targetArtifact.Identity.Sha256,
            "target",
            model,
            workload
        );

        EducationalExecution owner = EducationalExecution.CreateGraph(model, route, parameters);
        numericalStarted?.Invoke();
        EducationalExecutionForwardResult forward = owner.ForwardForBackward(
            workload,
            input,
            target,
            inputArtifact.Identity.Sha256
        );
        SnapshotArtifactSource observedForward = PrepareForward(forward);
        try
        {
            EducationalExecutionBackwardResult backward = owner.Backward(
                workload,
                forward,
                target,
                inputArtifact.Identity.Sha256
            );
            List<TensorPackRecord> backwardRecords =
            [
                .. backward.Gradients.Select(entry => ForwardTensorArtifacts.Capture(entry.Key, entry.Value)),
            ];
            backwardRecords.Add(ForwardTensorArtifacts.Capture("input_gradient", backward.InputGradient));
            backwardRecords.Add(
                ForwardTensorArtifacts.Capture(
                    "loss",
                    TensorView.AdmitContiguous([backward.Loss], new TensorShape([]), ElementDType.Binary32)
                )
            );
            return (observedForward, SnapshotTensorArtifacts.Prepare(backwardRecords));
        }
        catch
        {
            observedForward.Dispose();
            throw;
        }
    }

    /// <summary>
    /// Admits the retained configuration only for the graph case on the exact selected numeric route.
    /// </summary>
    private static ConfigurationRecord ReadConfiguration(RetainedSelftestCase fixture, ExecutionConfiguration route)
    {
        ConfigurationRecord configuration = RetainedSelftestConfiguration.Read(fixture);
        string mode = configuration.ExecutionConfiguration.ComputeDtype switch
        {
            NumericDtype.Float32 => "fp32",
            NumericDtype.Bfloat16 => "bf16",
            _ => throw new JsonException("Graph selftest source metadata requires an explicit fp32 or bf16 mode."),
        };
        if (
            fixture.CaseId != "case1_benign_graph_v1"
            || fixture.NumericMode != route.ComputeDtype
            || mode != fixture.NumericMode
        )
        {
            throw new JsonException(
                "Graph selftest must execute its retained case on the exact selected numeric route."
            );
        }
        return configuration;
    }

    /// <summary>Captures each block's next residual stream and the prediction, in graph order.</summary>
    private static SnapshotArtifactSource PrepareForward(EducationalExecutionForwardResult forward)
    {
        List<TensorPackRecord> forwardRecords = [];
        foreach (BlockActivationRecord block in forward.ActivationCache!.Blocks)
        {
            string name =
                "blocks." + block.BlockNumber.ToString("D8", CultureInfo.InvariantCulture) + ".next_residual_stream";
            forwardRecords.Add(ForwardTensorArtifacts.Capture(name, block.NextResidualStream));
        }
        forwardRecords.Add(ForwardTensorArtifacts.Capture("prediction", forward.Output));
        return SnapshotTensorArtifacts.Prepare(forwardRecords);
    }
}
