using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Threading.Tasks;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Runner.Executions;
using Kamerton.Educational.Runner.Forward;
using Kamerton.Educational.Runner.Operation;
using Kamerton.Educational.Tests.Executions;
using Kamerton.Educational.Tests.Forward;
using Kamerton.Educational.Tests.Runner;
using Kamerton.TensorPack;
using Xunit;

namespace Kamerton.Educational.Tests.Backward;

/// <summary>
/// Ordinary backward and isolated composition at the shipped process boundary, not tolerance certification.
/// </summary>
public sealed class BackwardOperationTests
{
    private static readonly string[] OutputRoles = ["gradient_snapshot", "backward_output"];

    /// <summary>
    /// Both routes retain the exact source-driven loss/gradient bytes and all content-only snapshot joins.
    /// </summary>
    [Theory]
    [InlineData(false, false, Label = "fp32-mse")]
    [InlineData(true, false, Label = "bf16-mse")]
    [InlineData(false, true, Label = "fp32-cross-entropy")]
    [InlineData(true, true, Label = "bf16-cross-entropy")]
    public async Task ShouldMatchNativeCompositionWhenOrdinaryBackwardUsesTheSameSources(
        bool bfloat16,
        bool crossEntropy
    )
    {
        // Given: Nonzero authenticated inputs and an independently owned native graph composition.
        LossIdentity loss = crossEntropy ? LossIdentity.SoftmaxCrossEntropy : LossIdentity.MeanSquaredError;
        using ForwardOperationTestContext ordinary = new(loss: loss, bfloat16: bfloat16);
        TensorPackRecord[] parameters = NonzeroParameters();
        ordinary.WritePack("parameters", parameters);
        ConfigureRequest(ordinary);
        EducationalExecution owner = CreateNativeOwner(parameters, bfloat16);
        TensorView input = TensorView.AdmitContiguous(
            [0.25F, -0.5F, 1.0F, 0.75F],
            new TensorShape([2, 2]),
            ElementDType.Binary32
        );
        TensorView target = crossEntropy
            ? TensorView.AdmitContiguous(new uint[2], new TensorShape([2]), ElementDType.Unsigned32)
            : TensorView.AdmitContiguous([0F, 0F, 1F, 0F], new TensorShape([2, 2]), ElementDType.Binary32);
        WorkloadConfiguration workload = new(2, loss);
        EducationalExecutionForwardResult forward = owner.Forward(
            workload,
            input,
            "native",
            target,
            retainActivationCache: true
        );
        EducationalExecutionBackwardResult expected = owner.Backward(workload, forward, target, "native");

        // When: Ordinary backward runs its own private forward/backward in the real child process.
        RunnerProcessParityTests.ProcessResult result = await RunnerProcessParityTests.RunBuiltAppHost(
            ordinary.DirectoryPath,
            "backward",
            BackwardCacheTestContext.FixtureEnvironment
        );

        // Then: Every output byte matches native composition without invoking held exported-cache routes.
        BackwardCacheTestContext.RequireSuccess(ordinary, result);
        Assert.Equal(
            TensorPackCodec.WriteTensorPack(
                expected.Gradients.Select(entry => ForwardTensorArtifacts.Capture(entry.Key, entry.Value))
            ),
            File.ReadAllBytes(ordinary.OutputPath("gradient_snapshot"))
        );
        Assert.Equal(
            TensorPackCodec.WriteTensorPack([
                ForwardTensorArtifacts.Capture("input_gradient", expected.InputGradient),
                ForwardOperationTestContext.Floating("loss", [], [expected.Loss]),
            ]),
            File.ReadAllBytes(ordinary.OutputPath("backward_output"))
        );
        using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(ordinary.ReportPath));
        Assert.Equal(
            OutputRoles,
            report
                .RootElement.GetProperty("outputs")
                .EnumerateArray()
                .Select(output => output.GetProperty("name").GetString())
        );
        JsonElement snapshot = Assert.Single(
            report.RootElement.GetProperty("provenance").GetProperty("snapshots").EnumerateArray()
        );
        Assert.Equal(15, snapshot.EnumerateObject().Count());
        Assert.Equal("backward", snapshot.GetProperty("snapshot_identity").GetProperty("producer_verb").GetString());
        Assert.Equal(
            owner.Snapshot.ParameterGenerationId.Value,
            snapshot.GetProperty("parameter_generation_id").GetString()
        );
        Assert.False(File.Exists(ordinary.OutputPath("activation_cache")));
        ordinary.RequireUnchangedInputs();
        Assert.False(OperationRouteRegistry.IsUnimplementedVerb("backward"));
    }

    /// <summary>
    /// An independently owned native graph over the same parameter records the ordinary request reads.
    /// </summary>
    private static EducationalExecution CreateNativeOwner(TensorPackRecord[] parameters, bool bfloat16)
    {
        ModelConfiguration model = new(2, 2, 2, 1, 2, true, 1.0E-6);
        Dictionary<string, TensorView> nativeParameters = parameters.ToDictionary(
            record => record.Name,
            record =>
                TensorView.AdmitContiguous(
                    ForwardOperationTestContext.Values(record),
                    new TensorShape(record.Dimensions),
                    ElementDType.Binary32
                )
        );
        return EducationalExecution.CreateGraph(
            model,
            EducationalExecutionTestContext.Execution(bfloat16),
            nativeParameters
        );
    }

    internal static void ConfigureRequest(ForwardOperationTestContext context)
    {
        context.Request["verb"] = "backward";
        context.Request["expected_outputs"] = new JsonArray();
        context.DeclareOutput("gradient_snapshot");
        context.DeclareOutput("backward_output");
        context.SaveRequest();
    }

    internal static TensorPackRecord[] NonzeroParameters()
    {
        List<TensorPackRecord> records = [];
        foreach (
            ParameterShapeDescriptor descriptor in ParameterShapePlan.Create(
                new ModelConfiguration(2, 2, 2, 1, 2, true, 1.0E-6)
            )
        )
        {
            float[] values =
                descriptor.Name.CanonicalName.EndsWith("normalization_scale", StringComparison.Ordinal) ? [1.0F, 0.875F]
                : descriptor.Name.CanonicalName == "output_projection.bias" ? [0.5F, -0.25F]
                : [0.5F, -0.125F, 0.25F, 0.75F];
            records.Add(
                ForwardOperationTestContext.Floating(descriptor.Name.CanonicalName, descriptor.Shape.Dimensions, values)
            );
        }

        return [.. records];
    }
}
