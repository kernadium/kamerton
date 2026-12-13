using System.Buffers.Binary;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Threading.Tasks;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.Engine.Parameter;
using Kamerton.Educational.Runner.Executions;
using Kamerton.Educational.Runner.Forward;
using Kamerton.Educational.Tests.ApplyOptimizer;
using Kamerton.Educational.Tests.Backward;
using Kamerton.Educational.Tests.Forward;
using Kamerton.Educational.Tests.Reset;
using Kamerton.Educational.Tests.Train;
using Kamerton.TensorPack;
using Xunit;

namespace Kamerton.Educational.Tests.Runner;

/// <summary>Ordinary report-consuming forward and strict parameter/gradient/update failure boundaries.</summary>
public sealed class OrdinarySourceRiskTests
{
    /// <summary>
    /// Actual later/reset producer reports authorize forward over exactly the produced primary bytes.
    /// </summary>
    [Theory]
    [InlineData(false, false, Label = "fp32-updated-forward")]
    [InlineData(true, false, Label = "bf16-updated-forward")]
    [InlineData(false, true, Label = "fp32-reset-forward")]
    [InlineData(true, true, Label = "bf16-reset-forward")]
    public async Task ShouldMatchNativeForwardWhenActualStateReportIsSupplied(bool bfloat16, bool resetProducer)
    {
        // Given: One real state producer and its current parameter/report lineage.
        using ApplyOptimizerTestContext producer = new(bfloat16);
        using ApplyOptimizerTestContext current = new(bfloat16);
        using ResetOperationTestContext reset = new(producer);
        if (resetProducer)
        {
            BackwardCacheTestContext.RequireSuccess(reset.Context, await reset.Run());
            current.ContinueFromReset(reset.Context);
        }
        else
        {
            await producer.Prepare();
            BackwardCacheTestContext.RequireSuccess(producer.Apply, await producer.Run());
            current.ContinueFrom(producer);
        }
        ForwardOperationTestContext context = current.Backward;
        context.Request["verb"] = "forward";
        context.Request["expected_outputs"] = new JsonArray();
        context.DeclareOutput("output");
        context.DeclareOutput("loss");
        context.SaveRequest();
        EngineRequest request = JsonSerializer.Deserialize<EngineRequest>(context.Request.ToJsonString())!;
        ForwardRequestContract contract = ForwardRequestContract.Admit(request);
        string path = Path.Combine(context.DirectoryPath, "request.json");
        ArtifactReference input = request.Inputs.Single(value => value.Name == "input");
        ArtifactReference target = request.Inputs.Single(value => value.Name == "target");
        ParameterRegistry parameters = ParameterRegistry.Capture(
            current.Model,
            ForwardTensorInputs.ReadParameters(
                path,
                request.Inputs.Single(value => value.Name == "parameters"),
                current.Model
            )
        );
        EducationalExecution native = EducationalExecution.AdoptGraphParameters(
            current.Model,
            request.RequestedExecution,
            parameters
        );
        EducationalExecutionForwardResult expected = native.Forward(
            contract.Configuration.WorkloadConfiguration!,
            ForwardTensorInputs.ReadBatch(path, input, current.Model, contract.Configuration.WorkloadConfiguration!),
            input.Sha256,
            ForwardTensorInputs.ReadBatch(path, target, current.Model, contract.Configuration.WorkloadConfiguration!)
        );

        // When: A real forward process authenticates the optional report and direct-reset event, if present.
        BackwardCacheTestContext.RequireSuccess(
            context,
            await RunnerProcessParityTests.RunBuiltAppHost(context.DirectoryPath, "forward")
        );

        // Then: Prediction/loss bytes equal the native graph over those exact primary bytes; no cache is published.
        Assert.Equal(ForwardTensorArtifacts.Capture("output", expected.Output), context.ReadOutput("output"));
        Assert.Equal(expected.Loss!.Value, ForwardOperationTestContext.Values(context.ReadOutput("loss"))[0]);
        Assert.False(File.Exists(context.OutputPath("activation_cache")));
    }

    /// <summary>
    /// Nonfinite FP32 primaries refuse through both ordinary graph entry points, on either storage route.
    /// </summary>
    [Theory]
    [InlineData("forward", false, Label = "fp32-forward-parameters")]
    [InlineData("backward", false, Label = "fp32-backward-parameters")]
    [InlineData("forward", true, Label = "bf16-forward-parameters")]
    [InlineData("backward", true, Label = "bf16-backward-parameters")]
    public async Task ShouldPublishNoGraphWhenPrimaryParametersAreNonfinite(string verb, bool bfloat16)
    {
        // Given: Complete source inventory with one authenticated NaN parameter.
        using ForwardOperationTestContext context = new(bfloat16: bfloat16, loss: LossIdentity.MeanSquaredError);
        if (verb == "backward")
        {
            BackwardOperationTests.ConfigureRequest(context);
        }
        ReplaceScalar(context, "parameters", float.NaN);
        context.SaveRequest();

        // When: The actual process decodes its primary parameter source.
        RunnerProcessParityTests.ProcessResult result = await RunnerProcessParityTests.RunBuiltAppHost(
            context.DirectoryPath,
            verb,
            BackwardCacheTestContext.FixtureEnvironment
        );

        // Then: Strict failure is distinct from format/identity errors and publishes no numerical output.
        RequireStrictFailure(context, result);
    }

    /// <summary>
    /// Nonfinite gradients and finite update overflow both preserve all four incoming state artifacts.
    /// </summary>
    [Theory]
    [InlineData(false, Label = "nonfinite-gradient")]
    [InlineData(true, Label = "finite-gradient-update-overflow")]
    public async Task ShouldPreserveStateWhenGradientAdmissionOrOptimizerArithmeticIsNonfinite(bool overflow)
    {
        // Given: A genuine backward report, with one supplied gradient and its exact payload references
        // reauthenticated.
        using ApplyOptimizerTestContext source = new();
        await source.Prepare();
        ReplaceScalar(source.Apply, "gradient_snapshot", overflow ? float.MaxValue : float.NaN);
        ArtifactReference artifact = source.Input("gradient_snapshot");
        source.MutateJson("gradient_snapshot_report", report =>
        {
            JsonNode output = report["outputs"]!
                .AsArray()
                .Single(value => value!["name"]!.GetValue<string>() == "gradient_snapshot")!;
            output["sha256"] = artifact.Sha256;
            output["byte_count"] = artifact.ByteCount;
            JsonNode payload = report["provenance"]!["snapshots"]![0]!["payload_inventory_identity"]!["artifact"]!;
            payload["sha256"] = artifact.Sha256;
            payload["byte_count"] = artifact.ByteCount;
        });

        // When: The actual apply process either admits the gradient or reaches strict optimizer arithmetic.
        RunnerProcessParityTests.ProcessResult result = await source.Run();

        // Then: No update is adopted; trusted source configuration exists only after complete gradient admission.
        RequireStrictFailure(source.Apply, result);
        TrainOperationFailureTests.RequireSourceConfiguration(source.Apply, authenticated: overflow);
    }

    private static void ReplaceScalar(ForwardOperationTestContext context, string role, float value)
    {
        byte[] bytes = File.ReadAllBytes(Path.Combine(context.DirectoryPath, role));
        TensorPackRecord[] records = TensorPackCodec.ReadTensorPack(
            bytes,
            TensorPackCodec.HashTensorPack(bytes),
            new TensorPackResourceBudget((ulong)bytes.Length, (uint)bytes.Length, (ulong)bytes.Length)
        );
        TensorPackRecord selected = records[0];
        byte[] payload = selected.Payload.ToArray();
        BinaryPrimitives.WriteSingleLittleEndian(payload, value);
        records[0] = new TensorPackRecord(selected.Name, selected.DType, selected.Dimensions, payload);
        context.WritePack(role, records);
    }

    private static void RequireStrictFailure(
        ForwardOperationTestContext context,
        RunnerProcessParityTests.ProcessResult result
    )
    {
        Assert.True(result.ExitCode == 3, File.ReadAllText(context.ReportPath));
        using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(context.ReportPath));
        Assert.Equal("non_finite", report.RootElement.GetProperty("error").GetProperty("reason_code").GetString());
        Assert.Empty(report.RootElement.GetProperty("outputs").EnumerateArray());
        Assert.All(context.Request["expected_outputs"]!.AsArray(), output =>
            Assert.False(File.Exists(context.OutputPath(output!["name"]!.GetValue<string>())))
        );
        context.RequireUnchangedInputs();
    }
}
