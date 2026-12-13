using System.Globalization;
using System.IO;
using System.Linq;
using System.Numerics;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Threading.Tasks;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Optimized.Kernels;
using Kamerton.Optimized.Runner.Executions;
using Kamerton.Optimized.Tests.Forward;
using Kamerton.Optimized.Tests.Graph;
using Kamerton.Optimized.Tests.TrainStep;
using Kamerton.TensorPack;
using Xunit;
using static Kamerton.Optimized.Tests.Executions.OptimizedExecutionTestContext;
using FloatTensor = Kamerton.Optimized.Kernels.FloatTensor<float>;

namespace Kamerton.Optimized.Tests.Backward;

/// <summary>
/// Actual ordinary dotnet_optimized backward agrees with native phases and binds the original three graph artifacts.
/// </summary>
public sealed class OptimizedBackwardOperationTests
{
    /// <summary>
    /// Graph-only and optimizer-configured requests use the same native graph math without requiring
    /// initialization/state.
    /// </summary>
    [Theory]
    [InlineData(false, false, false, Label = "fp32-mse-graph")]
    [InlineData(true, false, false, Label = "bf16-mse-graph")]
    [InlineData(false, true, false, Label = "fp32-ce-graph")]
    [InlineData(true, true, false, Label = "bf16-ce-graph")]
    [InlineData(false, false, true, Label = "fp32-mse-optimizer-config")]
    [InlineData(true, false, true, Label = "bf16-mse-optimizer-config")]
    [InlineData(false, true, true, Label = "fp32-ce-optimizer-config")]
    [InlineData(true, true, true, Label = "bf16-ce-optimizer-config")]
    public async Task ShouldMatchNativeBackwardWhenOnlyGraphArtifactsAreSupplied(
        bool bfloat16,
        bool crossEntropy,
        bool optimizer
    )
    {
        // Given: Exactly parameters/input/target, with no initialized-state or snapshot input.
        using OptimizedBackwardProcessContext context = new(bfloat16, crossEntropy, optimizer);

        // When: The real dotnet_optimized apphost performs its private forward and backward.
        NativeProcessRunResult run = await OptimizedOperationTestAssertions.RunProcessAsync(
            context.Process,
            context.Run
        );

        // Then: Both exact TensorPacks and complete gradient provenance match existing native composition.
        OptimizedOperationTestAssertions.RequireNativeProcessRun(
            run,
            bfloat16 ? () => RequireNative<BFloat16>(context) : () => RequireNative<float>(context)
        );
    }

    /// <summary>Standalone backward is the pre-update backward result of a composed actual executable step.</summary>
    [Theory]
    [InlineData(false, Label = "fp32")]
    [InlineData(true, Label = "bf16")]
    public async Task ShouldMatchComposedStepWhenOriginalGraphSourcesAreIdentical(bool bfloat16)
    {
        // Given: Actual initialized source bytes used by train-step and a three-input graph-only request.
        using OptimizedTrainStepProcessContext step = new(bfloat16);
        using OptimizedTrainStepProcessContext backward = new(bfloat16);
        OptimizedBackwardProcessContext.Configure(backward.Process);
        JsonArray inputs = backward.Request["inputs"]!.AsArray();
        foreach (
            JsonNode? input in inputs
                .Where(input => input!["name"]!.GetValue<string>() is not ("parameters" or "input" or "target"))
                .ToArray()
        )
        {
            inputs.Remove(input);
        }

        // When: Two actual apphosts run the ordinary and composed routes from the same original artifacts.
        Assert.Equal(0, await step.Run());
        Assert.Equal(0, await backward.Run());

        // Then: Every backward byte and pre-update source binding agrees without emitting any state or forward output.
        foreach (string role in new[] { "backward_output", "gradient_snapshot" })
        {
            Assert.Equal(
                File.ReadAllBytes(step.Process.OutputPath(role)),
                File.ReadAllBytes(backward.Process.OutputPath(role))
            );
        }

        JsonObject expected = JsonNode
            .Parse(OptimizedBackwardProcessContext.ReadSnapshot(step.Process).GetRawText())!
            .AsObject();
        expected["snapshot_identity"]!["producer_verb"] = "backward";
        Assert.Equal(
            ProtocolJson.Canonicalize(JsonSerializer.SerializeToUtf8Bytes(expected)),
            ProtocolJson.Canonicalize(
                JsonSerializer.SerializeToUtf8Bytes(OptimizedBackwardProcessContext.ReadSnapshot(backward.Process))
            )
        );
        Assert.False(File.Exists(backward.Process.OutputPath("output")));
        Assert.False(File.Exists(backward.Process.OutputPath("next_parameters")));
    }

    /// <summary>
    /// Equal BF16 arithmetic does not erase distinct original FP32 sources; replay and relocation preserve evidence.
    /// </summary>
    [Fact]
    public async Task ShouldKeepOriginalInputIdentityWhenDistinctSourcesRoundToTheSameComputeValues()
    {
        // Given: One original input differs by an FP32 ulp that disappears at BF16 materialization, plus exact
        // relocated replay.
        using OptimizedBackwardProcessContext first = new(bfloat16: true);
        using OptimizedBackwardProcessContext second = new(bfloat16: true);
        using OptimizedBackwardProcessContext replay = new(bfloat16: true);
        float[] changed = (float[])OptimizedGraphKnownAnswerData.Input.Clone();
        changed[0] = float.BitIncrement(changed[0]);
        second.Process.WritePack("input", [OptimizedForwardProcessContext.Floating("input", [2, 2], changed)]);
        replay.Process.Request["request_id"] = "relocated-backward-replay";

        // When: Each actual process computes a private backward from its immutable original source bytes.
        Assert.Equal(0, await first.Run());
        Assert.Equal(0, await second.Run());
        Assert.Equal(0, await replay.Run());

        // Then: Payloads remain exact while source identities differ only for the genuinely changed original input.
        foreach (string role in new[] { "backward_output", "gradient_snapshot" })
        {
            Assert.Equal(
                File.ReadAllBytes(first.Process.OutputPath(role)),
                File.ReadAllBytes(second.Process.OutputPath(role))
            );
            Assert.Equal(
                File.ReadAllBytes(first.Process.OutputPath(role)),
                File.ReadAllBytes(replay.Process.OutputPath(role))
            );
        }

        JsonElement original = OptimizedBackwardProcessContext.ReadSnapshot(first.Process);
        JsonElement different = OptimizedBackwardProcessContext.ReadSnapshot(second.Process);
        Assert.NotEqual(
            original.GetProperty("input_artifact_identities")[0].GetProperty("sha256").GetString(),
            different.GetProperty("input_artifact_identities")[0].GetProperty("sha256").GetString()
        );
        Assert.Equal(original.GetRawText(), OptimizedBackwardProcessContext.ReadSnapshot(replay.Process).GetRawText());
    }

    private static void RequireNative<TStorage>(OptimizedBackwardProcessContext context)
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        OptimizedForwardProcessContext process = context.Process;
        OptimizedExecution<TStorage> native = OptimizedExecution.CreateGraph<TStorage>(
            process.Model,
            process.Execution,
            Parameters(process.Model)
        );
        TensorViewBinding input = View<TStorage>(OptimizedGraphKnownAnswerData.Input, 2, 2);
        TensorViewBinding target = Target<TStorage>(process.Workload.LossIdentity == LossIdentity.SoftmaxCrossEntropy);
        OptimizedExecutionForwardResult<TStorage> forward = native.Forward(
            process.Workload,
            input,
            "native",
            target,
            true
        );
        OptimizedExecutionBackwardResult<TStorage> backward = native.Backward(
            process.Workload,
            forward,
            target,
            "native"
        );
        Assert.Equal(
            TensorPackCodec.WriteTensorPack([
                OptimizedTrainStepProcessContext.Record("input_gradient", backward.InputGradient),
                OptimizedTrainStepProcessContext.Record("loss", FloatTensor.Scalar(backward.Loss)),
            ]),
            File.ReadAllBytes(process.OutputPath("backward_output"))
        );
        Assert.Equal(
            TensorPackCodec.WriteTensorPack(
                backward.Gradients.Select(entry => OptimizedTrainStepProcessContext.Record(entry.Key, entry.Value))
            ),
            File.ReadAllBytes(process.OutputPath("gradient_snapshot"))
        );
        using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(process.ReportPath));
        Assert.Equal("success", report.RootElement.GetProperty("status").GetString());
        Assert.Equal(0, report.RootElement.GetProperty("exit_code").GetInt32());
        Assert.Equal(2, report.RootElement.GetProperty("outputs").GetArrayLength());
        Assert.Equal(3, report.RootElement.GetProperty("inputs").GetArrayLength());
        JsonElement provenance = report.RootElement.GetProperty("provenance");
        Assert.Empty(provenance.GetProperty("train_steps").EnumerateArray());
        Assert.Equal(JsonValueKind.Null, provenance.GetProperty("update_evidence").ValueKind);
        Assert.Equal(JsonValueKind.Null, provenance.GetProperty("source_state_configuration_sha256").ValueKind);
        JsonElement snapshot = Assert.Single(provenance.GetProperty("snapshots").EnumerateArray());
        AssertGradientSnapshot(snapshot, native.Snapshot.ParameterGenerationId.Value, context);
        foreach (JsonElement artifact in report.RootElement.GetProperty("outputs").EnumerateArray())
        {
            byte[] bytes = File.ReadAllBytes(process.OutputPath(artifact.GetProperty("name").GetString()!));
            Assert.Equal(
                bytes.Length.ToString(CultureInfo.InvariantCulture),
                artifact.GetProperty("byte_count").GetString()
            );
            Assert.Equal(TensorPackCodec.HashTensorPack(bytes), artifact.GetProperty("sha256").GetString());
        }
    }

    /// <summary>
    /// The gradient snapshot binds the native generation, the exact configuration, producer and inputs.
    /// </summary>
    private static void AssertGradientSnapshot(
        JsonElement snapshot,
        string parameterGenerationId,
        OptimizedBackwardProcessContext context
    )
    {
        Assert.Equal(parameterGenerationId, snapshot.GetProperty("parameter_generation_id").GetString());
        Assert.Equal(
            snapshot.GetProperty("parameter_generation_id").GetString(),
            snapshot.GetProperty("parameter_fingerprint_sha256").GetString()
        );
        Assert.Equal("backward", snapshot.GetProperty("snapshot_identity").GetProperty("producer_verb").GetString());
        Assert.Equal("gradient_snapshot_v1", snapshot.GetProperty("snapshot_identity").GetProperty("type").GetString());
        Assert.Equal(
            ProtocolJson.CanonicalSha256(JsonSerializer.SerializeToUtf8Bytes(context.Process.Request["configuration"])),
            snapshot.GetProperty("configuration_sha256").GetString()
        );
        OptimizedOperationTestAssertions.RequireSnapshotProducerAndInputs(
            snapshot,
            context.Input("input")["sha256"]!.GetValue<string>(),
            context.Input("target")["sha256"]!.GetValue<string>()
        );
    }
}
