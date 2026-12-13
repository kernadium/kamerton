using System;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Threading.Tasks;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.Runner;
using Kamerton.Educational.Runner.Backward;
using Kamerton.Educational.Runner.Executions;
using Kamerton.Educational.Runner.Forward;
using Kamerton.Educational.Runner.TrainStep;
using Kamerton.Educational.Tests.ApplyOptimizer;
using Kamerton.Educational.Tests.Backward;
using Kamerton.Educational.Tests.Forward;
using Kamerton.Educational.Tests.TrainStep;
using Kamerton.RunnerSupport;
using Kamerton.RunnerSupport.Admission;
using Kamerton.SnapshotArtifacts;
using Kamerton.TensorPack;
using Xunit;

namespace Kamerton.Educational.Tests.Graph;

/// <summary>
/// Direct pre-admitted engine primitives; diagnostic activation remains separate from ordinary cache support.
/// </summary>
public sealed class PreparedGraphOperationTests
{
    /// <summary>
    /// The dormant producer/consumer codec joins real native caches and publishes the same backward tensors.
    /// </summary>
    [Theory]
    [InlineData(false, Label = "fp32-private-cache")]
    [InlineData(true, Label = "bf16-private-cache")]
    public void ShouldMatchOrdinaryBackwardWhenPrivateCacheProducerIsAuthenticated(bool bfloat16)
    {
        // Given: A direct native cache-producing primitive, not an activated ordinary forward variant.
        using ForwardOperationTestContext producer = new(bfloat16: bfloat16, loss: LossIdentity.MeanSquaredError);
        producer.DeclareOutput("activation_cache");
        Assert.Equal(0, ExecutePrepared(producer));
        using ForwardOperationTestContext cached = new(bfloat16: bfloat16, loss: LossIdentity.MeanSquaredError);
        using ForwardOperationTestContext ordinary = new(bfloat16: bfloat16, loss: LossIdentity.MeanSquaredError);
        ConfigureBackward(cached, producer);
        ConfigureBackward(ordinary);
        SelectDiagnostics(cached);
        SelectDiagnostics(ordinary);

        // When: The dormant cache admission joins the report/inventory, then both direct primitives run actual
        // backward.
        Assert.Equal(0, ExecutePrepared(cached));
        Assert.Equal(0, ExecutePrepared(ordinary));

        // Then: Every numerical/selected-diagnostic byte agrees and no ordinary activation guard was removed.
        foreach (string role in new[] { "gradient_snapshot", "backward_output", "diagnostic_capture" })
        {
            Assert.Equal(File.ReadAllBytes(ordinary.OutputPath(role)), File.ReadAllBytes(cached.OutputPath(role)));
        }
        producer.RequireUnchangedInputs();
        cached.RequireUnchangedInputs();
        ordinary.RequireUnchangedInputs();
        Assert.False(AdmittedRequestExecution.HasUnactivatedDiagnosticCapture(Parse(producer)));
        RequireDiagnosticInventory(cached);
    }

    /// <summary>
    /// Private diagnostic training retains the ordinary result bytes while testing the dormant publication branch.
    /// </summary>
    [Theory]
    [InlineData(false, Label = "fp32-private-diagnostics")]
    [InlineData(true, Label = "bf16-private-diagnostics")]
    public async Task ShouldPreserveTrainingBytesWhenPrivateDiagnosticPrimitiveExecutes(bool bfloat16)
    {
        // Given: Identical source state and a selected diagnostic output in only the direct primitive.
        using ApplyOptimizerTestContext source = new(bfloat16);
        using TrainStepOperationTestContext captured = new(source);
        using TrainStepOperationTestContext ordinary = new(source);
        SelectDiagnostics(captured.Context);

        // When: The direct pre-admitted primitive and an ordinary actual process perform equivalent native work.
        Assert.Equal(0, ExecutePrepared(captured.Context));
        BackwardCacheTestContext.RequireSuccess(ordinary.Context, await ordinary.Run());

        // Then: All ordinary artifacts stay byte-identical and selected signals bind the actual consumed cache.
        foreach (OutputDeclaration output in Parse(ordinary.Context).ExpectedOutputs)
        {
            Assert.Equal(
                File.ReadAllBytes(ordinary.Context.OutputPath(output.Name)),
                File.ReadAllBytes(captured.Context.OutputPath(output.Name))
            );
        }
        RequireDiagnosticInventory(captured.Context);
        captured.Context.RequireUnchangedInputs();
        Assert.True(AdmittedRequestExecution.HasUnactivatedDiagnosticCapture(Parse(captured.Context)));
    }

    /// <summary>A reauthenticated contradictory producer cannot restore cache authority or publish gradients.</summary>
    [Fact]
    public void ShouldRejectPrivateCacheWhenProducerParameterFingerprintContradicts()
    {
        // Given: A real native exported cache whose retained report has one forged fingerprint.
        using ForwardOperationTestContext producer = new(loss: LossIdentity.MeanSquaredError);
        producer.DeclareOutput("activation_cache");
        Assert.Equal(0, ExecutePrepared(producer));
        using ForwardOperationTestContext consumer = new(loss: LossIdentity.MeanSquaredError);
        ConfigureBackward(consumer, producer);
        JsonObject report = JsonNode.Parse(File.ReadAllBytes(producer.ReportPath))!.AsObject();
        report["provenance"]!["snapshots"]![0]!["parameter_fingerprint_sha256"] = new string('0', 64);
        consumer.WriteArtifact(
            "activation_cache_report",
            ProtocolJson.Canonicalize(JsonSerializer.SerializeToUtf8Bytes(report)),
            ProtocolConstants.ContractId,
            "application/json"
        );

        // When: The dormant admission primitive checks the complete existing snapshot binding.
        Assert.Throws<ArgumentException>(() => ExecutePrepared(consumer));

        // Then: No private candidate or successful output is published and all source bytes survive.
        Assert.False(File.Exists(consumer.ReportPath));
        Assert.All(Parse(consumer).ExpectedOutputs, output =>
            Assert.False(File.Exists(consumer.OutputPath(output.Name)))
        );
        consumer.RequireUnchangedInputs();
    }

    private static void ConfigureBackward(
        ForwardOperationTestContext context,
        ForwardOperationTestContext? producer = null
    )
    {
        context.Request["verb"] = producer is null ? "backward" : "backward-from-cache";
        context.Request["expected_outputs"] = new JsonArray();
        context.DeclareOutput("backward_output");
        context.DeclareOutput("gradient_snapshot");
        if (producer is not null)
        {
            JsonArray inputs = context.Request["inputs"]!.AsArray();
            inputs.Remove(inputs.Single(input => input!["name"]!.GetValue<string>() == "input"));
            context.WriteArtifact(
                "activation_cache",
                File.ReadAllBytes(producer.OutputPath("activation_cache")),
                ForwardRequestContract.TensorPackContract,
                ForwardRequestContract.TensorPackMediaType
            );
            context.WriteArtifact(
                "activation_cache_report",
                File.ReadAllBytes(producer.ReportPath),
                ProtocolConstants.ContractId,
                "application/json"
            );
        }
    }

    private static void SelectDiagnostics(ForwardOperationTestContext context)
    {
        context.WriteArtifact(
            "diagnostic_capture_selection",
            "{\"signal_groups\":[\"gated_activation_gradients\",\"layer_activation_gradients\",\"output_gradient\",\"per_sample_losses\"]}"u8.ToArray(),
            ProtocolConstants.ContractId,
            "application/json"
        );
        context.DeclareOutput("diagnostic_capture");
    }

    private static int ExecutePrepared(ForwardOperationTestContext context)
    {
        context.SaveRequest();
        EngineRequest request = Parse(context);
        string path = Path.Combine(context.DirectoryPath, "request.json");
        string digest = ProtocolJson.CanonicalSha256(File.ReadAllBytes(path));
        RunnerInvocation invocation = new(request.Verb, path, context.ReportPath)
        {
            SourceContext = SnapshotSourceContext.FromValues(new string('1', 40), new string('2', 40)),
        };
        ArtifactPath.AuthenticateInputs(path, request);
        ArtifactPublicationPlan plan = ArtifactPath.ResolveOutputPlan(path, context.ReportPath, request);
        ValidatedExecutionConfiguration execution = ExecutionConfigurationMapper.FromProtocol(
            request.RequestedExecution
        );
        bool started = false;
        string? sourceStateConfigurationSha256 = null;
        return request.Verb switch
        {
            "forward" => ForwardOperation.ExecutePrepared(
                invocation,
                request,
                digest,
                plan,
                execution,
                ForwardRequestContract.Admit(request),
                _ => GraphSnapshotBindingTests.UnitProducer()
            ),
            "train-step" => TrainStepOperation.ExecutePrepared(
                invocation,
                request,
                digest,
                plan,
                execution,
                TrainStepRequestContract.Admit(request),
                _ => GraphSnapshotBindingTests.UnitProducer(),
                ref started,
                ref sourceStateConfigurationSha256
            ),
            _ => BackwardOperation.ExecutePrepared(
                invocation,
                request,
                digest,
                plan,
                execution,
                BackwardRequestContract.Admit(request),
                _ => GraphSnapshotBindingTests.UnitProducer(),
                ref started
            ),
        };
    }

    private static EngineRequest Parse(ForwardOperationTestContext context)
    {
        return JsonSerializer.Deserialize<EngineRequest>(context.Request.ToJsonString())!;
    }

    private static void RequireDiagnosticInventory(ForwardOperationTestContext context)
    {
        byte[] bytes = File.ReadAllBytes(context.OutputPath("diagnostic_capture"));
        TensorPackRecord[] records = TensorPackCodec.ReadTensorPack(
            bytes,
            TensorPackCodec.HashTensorPack(bytes),
            new TensorPackResourceBudget((ulong)bytes.Length, (uint)bytes.Length, (ulong)bytes.Length)
        );
        Assert.Contains(records, record => record.Name == "output_gradient");
        Assert.Contains(records, record => record.Name == "layers.00000001.activation_gradient");
        Assert.Contains(records, record => record.Name == "blocks.00000000.gated_activation_gradient");
        Assert.Equal(ElementDType.Binary32, records.Single(record => record.Name == "per_sample_loss").DType);
        Assert.Equal(64UL, records.Single(record => record.Name == "metadata.cache_integrity_digest").Dimensions[0]);
    }
}
