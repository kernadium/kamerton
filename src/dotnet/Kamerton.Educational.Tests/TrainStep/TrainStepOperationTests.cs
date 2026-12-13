using System;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Threading.Tasks;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.Optimizer;
using Kamerton.Educational.Runner.Executions;
using Kamerton.Educational.Runner.Forward;
using Kamerton.Educational.Tests.ApplyOptimizer;
using Kamerton.Educational.Tests.Backward;
using Kamerton.Educational.Tests.Forward;
using Kamerton.Educational.Tests.Reset;
using Kamerton.Educational.Tests.Runner;
using Kamerton.SnapshotArtifacts;
using Kamerton.TensorPack;
using Xunit;

namespace Kamerton.Educational.Tests.TrainStep;

/// <summary>
/// Executable lifecycle and exact within-engine composition checks, not TOL conformance certification.
/// </summary>
public sealed class TrainStepOperationTests
{
    private static readonly string[] SignalGroups =
    [
        "gated_activation_gradients",
        "layer_activation_gradients",
        "output_gradient",
        "per_sample_losses",
    ];

    /// <summary>
    /// The same graph and optimizer work produces the same complete state across both executable compositions.
    /// </summary>
    [Theory]
    [InlineData(false, false, false, false, Label = "fp32-adamw32-mse")]
    [InlineData(true, false, false, false, Label = "bf16-adamw32-mse")]
    [InlineData(false, true, false, false, Label = "fp32-q8-mse")]
    [InlineData(true, true, false, false, Label = "bf16-q8-mse")]
    [InlineData(false, false, true, false, Label = "fp32-adamw32-cross-entropy")]
    [InlineData(true, false, true, false, Label = "bf16-adamw32-cross-entropy")]
    [InlineData(false, false, false, true, Label = "fp32-partial-freeze")]
    [InlineData(true, true, false, true, Label = "bf16-q8-partial-freeze")]
    public async Task ShouldMatchIsolatedPhasesWhenOneCompleteTrainStepExecutes(
        bool bfloat16,
        bool hybrid,
        bool crossEntropy,
        bool freeze
    )
    {
        // Given: One native initialization and exactly matching ordinary graph/optimizer source bytes.
        using ApplyOptimizerTestContext source = new(bfloat16, hybrid);
        if (freeze)
        {
            source.WriteFreeze(["0"]);
        }
        if (crossEntropy)
        {
            source.Backward.Request["configuration"]!["workload_configuration"]!["loss_identity"] =
                "softmax_cross_entropy";
            source.Apply.Request["configuration"]!["workload_configuration"]!["loss_identity"] =
                "softmax_cross_entropy";
            source.Backward.WritePack(
                "target",
                [new("target", ElementDType.Unsigned32, [2], new byte[2 * sizeof(uint)])]
            );
        }

        using TrainStepOperationTestContext combined = new(source);

        // When: A real combined process and the real backward/apply pair execute independently.
        BackwardCacheTestContext.RequireSuccess(combined.Context, await combined.Run());
        await source.Prepare();
        BackwardCacheTestContext.RequireSuccess(source.Apply, await source.Run());

        // Then: All shared payload bytes and freshness identities match without a tolerance or another numeric store.
        foreach (
            string role in new[]
            {
                "next_parameters",
                "next_optimizer_state",
                "next_optimizer_state_tensorpack",
                "next_neuron_reset_ledger",
            }
        )
        {
            Assert.Equal(
                File.ReadAllBytes(source.Apply.OutputPath(role)),
                File.ReadAllBytes(combined.Context.OutputPath(role))
            );
        }

        foreach (string role in new[] { "backward_output", "gradient_snapshot" })
        {
            Assert.Equal(
                File.ReadAllBytes(source.Backward.OutputPath(role)),
                File.ReadAllBytes(combined.Context.OutputPath(role))
            );
        }

        EducationalExecutionStepResult native = RunNativeStep(source, crossEntropy);
        Assert.Equal(
            TensorPackCodec.WriteTensorPack([ForwardTensorArtifacts.Capture("output", native.Output)]),
            File.ReadAllBytes(combined.Context.OutputPath("output"))
        );
        Assert.Equal(
            bfloat16 ? ElementDType.BFloat16 : ElementDType.Binary32,
            combined.Context.ReadOutput("output").DType
        );
        RequireGenerationBindings(combined.Context, "0", "1");
    }

    /// <summary>The native owner's own train step over the same request inputs, for the output comparison.</summary>
    private static EducationalExecutionStepResult RunNativeStep(ApplyOptimizerTestContext source, bool crossEntropy)
    {
        string requestPath = Path.Combine(source.Backward.DirectoryPath, "request.json");
        EngineRequest request = ProtocolJson.DeserializeRequest(File.ReadAllBytes(requestPath));
        WorkloadConfiguration workload = new(
            2,
            crossEntropy ? LossIdentity.SoftmaxCrossEntropy : LossIdentity.MeanSquaredError
        );
        return source.Native.TrainStep(
            workload,
            ForwardTensorInputs.ReadBatch(
                requestPath,
                request.Inputs.Single(artifact => artifact.Name == "input"),
                source.Model,
                workload
            ),
            ForwardTensorInputs.ReadBatch(
                requestPath,
                request.Inputs.Single(artifact => artifact.Name == "target"),
                source.Model,
                workload
            ),
            request.Inputs.Single(artifact => artifact.Name == "input").Sha256
        );
    }

    /// <summary>
    /// Train consumes a real reset event once as lineage, not as an instruction to reinitialize again.
    /// </summary>
    [Theory]
    [InlineData(false, Label = "adamw32")]
    [InlineData(true, Label = "q8")]
    public async Task ShouldPreserveResetHistoryWhenTrainingConsumesProducedResetState(bool hybrid)
    {
        // Given: A reset process's actual state, event, initialization lineage and successful producer report.
        using ApplyOptimizerTestContext source = new(hybrid: hybrid);
        using ResetOperationTestContext reset = new(source);
        BackwardCacheTestContext.RequireSuccess(reset.Context, await reset.Run());
        source.ContinueFromReset(reset.Context);
        using TrainStepOperationTestContext train = new(source);
        byte[] history = File.ReadAllBytes(Path.Combine(train.Context.DirectoryPath, "last_reset_event"));

        // When: One complete train-step consumes that state through the executable boundary.
        BackwardCacheTestContext.RequireSuccess(train.Context, await train.Run());

        // Then: Only the optimizer count advances; reset history is neither replayed nor replaced.
        Assert.Equal(history, File.ReadAllBytes(Path.Combine(train.Context.DirectoryPath, "last_reset_event")));
        Assert.Equal(
            File.ReadAllBytes(Path.Combine(train.Context.DirectoryPath, "neuron_reset_ledger")),
            File.ReadAllBytes(train.Context.OutputPath("next_neuron_reset_ledger"))
        );
        RequireGenerationBindings(train.Context, "0", "1");
        Assert.False(File.Exists(train.Context.OutputPath("neuron_reset_event")));
    }

    /// <summary>
    /// All-frozen continuation must advance freshness even when the parameter payload remains byte-identical.
    /// </summary>
    [Theory]
    [InlineData(false, Label = "adamw32")]
    [InlineData(true, Label = "q8")]
    public async Task ShouldAdvanceGenerationWhenFrozenTrainStepsContinueFromActualReports(bool hybrid)
    {
        // Given: A request-local freeze over every real cohort and two independent process requests.
        using ApplyOptimizerTestContext source = new(hybrid: hybrid);
        OptimizerCohortLayout layout = OptimizerCohortLayout.Create(ParameterShapePlan.Create(source.Model));
        source.WriteFreeze([
            .. Enumerable
                .Range(0, checked((int)layout.CohortCount))
                .Select(value => value.ToString(CultureInfo.InvariantCulture)),
        ]);
        using TrainStepOperationTestContext first = new(source);
        using TrainStepOperationTestContext next = new(source);

        // When: A second real train-step consumes the first's exact four-member state and successful report.
        BackwardCacheTestContext.RequireSuccess(first.Context, await first.Run());
        next.ContinueFrom(first.Context);
        BackwardCacheTestContext.RequireSuccess(next.Context, await next.Run());

        // Then: Parameters stay unchanged but the count and report-bound generation advance once per transaction.
        byte[] initial = File.ReadAllBytes(Path.Combine(first.Context.DirectoryPath, "parameters"));
        Assert.Equal(initial, File.ReadAllBytes(first.Context.OutputPath("next_parameters")));
        Assert.Equal(initial, File.ReadAllBytes(next.Context.OutputPath("next_parameters")));
        RequireGenerationBindings(first.Context, "0", "1");
        RequireGenerationBindings(next.Context, "1", "2");
    }

    /// <summary>Held diagnostic publication cannot activate through an otherwise supported training step.</summary>
    [Theory]
    [InlineData(false, Label = "fp32")]
    [InlineData(true, Label = "bf16")]
    public async Task ShouldRefuseHeldDiagnosticsWhenCaptureIsSelected(bool bfloat16)
    {
        // Given: The same selected signal groups on a combined step and an ordinary backward.
        using ApplyOptimizerTestContext source = new(bfloat16);
        using TrainStepOperationTestContext combined = new(source);
        foreach (ForwardOperationTestContext context in new[] { combined.Context, source.Backward })
        {
            context.WriteArtifact(
                "diagnostic_capture_selection",
                ProtocolJson.Canonicalize(JsonSerializer.SerializeToUtf8Bytes(new { signal_groups = SignalGroups })),
                ProtocolConstants.ContractId,
                "application/json"
            );
            context.DeclareOutput("diagnostic_capture");
        }

        // When: The ordinary step requests the held diagnostic role.
        RunnerProcessParityTests.ProcessResult result = await combined.Run();

        // Then: No training or diagnostic artifact is published and all authenticated inputs survive.
        Assert.Equal(1, result.ExitCode);
        combined.Context.RequireUnchangedInputs();
        using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(combined.Context.ReportPath));
        Assert.Equal(
            "operation_not_implemented",
            report.RootElement.GetProperty("error").GetProperty("reason_code").GetString()
        );
        Assert.Empty(report.RootElement.GetProperty("outputs").EnumerateArray());
        Assert.False(File.Exists(combined.Context.OutputPath("next_parameters")));
        Assert.False(File.Exists(combined.Context.OutputPath("diagnostic_capture")));
        Assert.False(File.Exists(combined.Context.OutputPath("activation_cache")));
    }

    internal static void RequireGenerationBindings(
        ForwardOperationTestContext context,
        string beforeCount,
        string afterCount
    )
    {
        using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(context.ReportPath));
        JsonElement provenance = report.RootElement.GetProperty("provenance");
        JsonElement evidence = provenance.GetProperty("update_evidence");
        JsonElement before = evidence.GetProperty("before");
        JsonElement after = evidence.GetProperty("after");
        Assert.Equal(beforeCount, before.GetProperty("update_count").GetString());
        Assert.Equal(afterCount, after.GetProperty("update_count").GetString());
        Assert.NotEqual(
            before.GetProperty("parameter_generation_id").GetString(),
            after.GetProperty("parameter_generation_id").GetString()
        );
        foreach (JsonElement snapshot in provenance.GetProperty("snapshots").EnumerateArray())
        {
            Assert.Equal(
                before.GetProperty("parameter_generation_id").GetString(),
                snapshot.GetProperty("parameter_generation_id").GetString()
            );
            Assert.Equal(
                "train-step",
                snapshot.GetProperty("snapshot_identity").GetProperty("producer_verb").GetString()
            );
        }

        Assert.Equal(
            1,
            provenance
                .GetProperty("snapshots")
                .EnumerateArray()
                .Count(snapshot =>
                    snapshot.GetProperty("snapshot_identity").GetProperty("type").GetString() == "gradient_snapshot_v1"
                )
        );
        Assert.Empty(provenance.GetProperty("train_steps").EnumerateArray());
        Assert.Equal(
            after.GetProperty("parameter_generation_id").GetString(),
            StateProducerReport
                .UpdatedGeneration(JsonSerializer.Deserialize<EngineReport>(File.ReadAllBytes(context.ReportPath))!)
                .Value
        );
    }
}
