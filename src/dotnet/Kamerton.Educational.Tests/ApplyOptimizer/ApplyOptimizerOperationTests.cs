using System;
using System.Buffers.Binary;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Threading.Tasks;
using Kamerton.Contracts.V1;
using Kamerton.Educational.Engine;
using Kamerton.Educational.Optimizer;
using Kamerton.Educational.Runner.Executions;
using Kamerton.Educational.Runner.Forward;
using Kamerton.Educational.Runner.Graph;
using Kamerton.Educational.Runner.Optimizer;
using Kamerton.Educational.Tests.Backward;
using Kamerton.Educational.Tests.Runner;
using Kamerton.SnapshotArtifacts;
using Xunit;

namespace Kamerton.Educational.Tests.ApplyOptimizer;

/// <summary>
/// Actual single-update commands, with native persisted-state and specification-derived transition checks.
/// </summary>
public sealed class ApplyOptimizerOperationTests
{
    /// <summary>
    /// Both admitted optimizer variants consume only the producer's imported gradients and publish one complete update.
    /// </summary>
    [Theory]
    [InlineData(false, false, Label = "fp32-adamw32")]
    [InlineData(true, false, Label = "bf16-adamw32")]
    [InlineData(false, true, Label = "fp32-q8")]
    [InlineData(true, true, Label = "bf16-q8")]
    public async Task ShouldPublishOneNativeUpdateWhenCompleteStateAndProducedGradientsAuthenticate(
        bool bfloat16,
        bool hybrid
    )
    {
        // Given: Nonzero initialized parameters and actual backward-process gradients, including eligible q8 matrices.
        using ApplyOptimizerTestContext context = new(bfloat16, hybrid);
        await context.Prepare();
        ArtifactReference gradient = context.Input("gradient_snapshot");
        GradientRegistry imported = context.Native.CaptureImportedGradients(
            ForwardTensorInputs.ReadParameters(
                Path.Combine(context.Apply.DirectoryPath, "request.json"),
                gradient,
                context.Model
            )
        );
        using JsonDocument producer = JsonDocument.Parse(File.ReadAllBytes(context.Backward.ReportPath));
        JsonElement snapshot = producer.RootElement.GetProperty("provenance").GetProperty("snapshots")[0];
        OptimizerPhaseIdentity phase = new(
            snapshot.GetProperty("configuration_sha256").GetString()!,
            snapshot.GetProperty("input_artifact_identities")[0],
            snapshot.GetProperty("target_artifact_identity"),
            GraphSnapshotBinding.ContentIdentity(context.Input("freeze_selection"))
        );

        // When: The executable applies exactly those supplied gradients; an independent native owner applies the same
        // registry.
        RunnerProcessParityTests.ProcessResult result = await context.Run();
        _ = context.Native.ApplyOptimizerGradients(imported, phase);

        // Then: Parameters, moments and lineage agree bytewise, with exact once-only update evidence and current
        // descriptor provenance.
        BackwardCacheTestContext.RequireSuccess(context.Apply, result);
        using EducationalExecutionCheckpoint expected = context.Native.DumpState();
        using JsonDocument actualDescriptor = JsonDocument.Parse(
            File.ReadAllBytes(context.Apply.OutputPath("next_optimizer_state"))
        );
        Assert.Equal(
            expected.ParameterGenerationId.Value,
            actualDescriptor.RootElement.GetProperty("parameter_generation_id").GetString()
        );
        using Stream parameters = expected.OpenParameters();
        using Stream state = expected.OpenOptimizerState();
        using Stream ledger = expected.OpenGenerationLedger();
        Assert.Equal(
            ApplyOptimizerTestContext.ReadAll(parameters),
            File.ReadAllBytes(context.Apply.OutputPath("next_parameters"))
        );
        Assert.Equal(
            ApplyOptimizerTestContext.ReadAll(state),
            File.ReadAllBytes(context.Apply.OutputPath("next_optimizer_state_tensorpack"))
        );
        Assert.Equal(
            ApplyOptimizerTestContext.ReadAll(ledger),
            File.ReadAllBytes(context.Apply.OutputPath("next_neuron_reset_ledger"))
        );
        Assert.NotEqual(
            File.ReadAllBytes(Path.Combine(context.Apply.DirectoryPath, "parameters")),
            File.ReadAllBytes(context.Apply.OutputPath("next_parameters"))
        );
        Assert.Equal(
            1UL,
            BinaryPrimitives.ReadUInt64LittleEndian(
                context.ReadPack("next_optimizer_state_tensorpack")["optimizer_state.update_count"].Payload
            )
        );
        RequireEvidence(context, "0", "1");
    }

    /// <summary>
    /// An all-frozen request advances generation and diagnostic update count without changing parameter values.
    /// </summary>
    [Theory]
    [InlineData(false, Label = "adamw32")]
    [InlineData(true, Label = "q8")]
    public async Task ShouldPreserveParameterBitsWhenAllCohortsAreFrozen(bool hybrid)
    {
        // Given: A complete request-local freeze mask over actual produced gradients.
        using ApplyOptimizerTestContext context = new(hybrid: hybrid);
        await context.Prepare();
        OptimizerCohortLayout layout = OptimizerCohortLayout.Create(ParameterShapePlan.Create(context.Model));
        context.WriteFreeze([
            .. Enumerable
                .Range(0, checked((int)layout.CohortCount))
                .Select(value => value.ToString(CultureInfo.InvariantCulture)),
        ]);

        // When: A single frozen optimizer update executes.
        RunnerProcessParityTests.ProcessResult result = await context.Run();

        // Then: Parameter and ledger bytes are unchanged despite the required one-step diagnostic count.
        BackwardCacheTestContext.RequireSuccess(context.Apply, result);
        Assert.Equal(
            File.ReadAllBytes(Path.Combine(context.Apply.DirectoryPath, "parameters")),
            File.ReadAllBytes(context.Apply.OutputPath("next_parameters"))
        );
        Assert.Equal(
            File.ReadAllBytes(Path.Combine(context.Apply.DirectoryPath, "neuron_reset_ledger")),
            File.ReadAllBytes(context.Apply.OutputPath("next_neuron_reset_ledger"))
        );
        Assert.Equal(
            1UL,
            BinaryPrimitives.ReadUInt64LittleEndian(
                context.ReadPack("next_optimizer_state_tensorpack")["optimizer_state.update_count"].Payload
            )
        );
        RequireEvidence(context, "0", "1");
    }

    /// <summary>A retained reset event is consumed as historical lineage, never replayed as an action.</summary>
    [Theory]
    [InlineData(false, false, Label = "adamw32-reset")]
    [InlineData(false, true, Label = "q8-reset")]
    [InlineData(true, false, Label = "bf16-adamw32-reset-ordinary")]
    [InlineData(true, true, Label = "bf16-q8-reset-ordinary")]
    public async Task ShouldPreserveResetLineageWhenApplyingAfterAProducedReset(bool bfloat16, bool hybrid)
    {
        // Given: The actual reset executable's event/report, retained initialization record and exact post-reset state.
        using ApplyOptimizerTestContext context = new(bfloat16, hybrid, reset: true);
        await context.Prepare();

        // When: The executable resumes that lineage and applies one produced gradient set.
        RunnerProcessParityTests.ProcessResult result = await context.Run();

        // Then: The generation ledger remains the same historical reset lineage; no implicit reset event is published.
        BackwardCacheTestContext.RequireSuccess(context.Apply, result);
        Assert.Equal(
            File.ReadAllBytes(Path.Combine(context.Apply.DirectoryPath, "neuron_reset_ledger")),
            File.ReadAllBytes(context.Apply.OutputPath("next_neuron_reset_ledger"))
        );
        RequireEvidence(context, "0", "1");
    }

    private static void RequireEvidence(ApplyOptimizerTestContext context, string beforeCount, string afterCount)
    {
        using JsonDocument document = JsonDocument.Parse(File.ReadAllBytes(context.Apply.ReportPath));
        JsonElement report = document.RootElement;
        JsonElement provenance = report.GetProperty("provenance");
        Assert.Equal(
            context.SourceConfigurationSha256,
            provenance.GetProperty("source_state_configuration_sha256").GetString()
        );
        JsonElement evidence = provenance.GetProperty("update_evidence");
        Assert.Equal(3, evidence.EnumerateObject().Count());
        Assert.Equal(beforeCount, evidence.GetProperty("before").GetProperty("update_count").GetString());
        Assert.Equal(afterCount, evidence.GetProperty("after").GetProperty("update_count").GetString());
        Assert.Equal(
            context.Input("freeze_selection").Sha256,
            evidence.GetProperty("freeze_selection_artifact_identity").GetProperty("sha256").GetString()
        );
        foreach (string side in new[] { "before", "after" })
        {
            JsonElement transition = evidence.GetProperty(side);
            Assert.Equal(6, transition.EnumerateObject().Count());
            foreach (
                string role in new[]
                {
                    "parameters",
                    "optimizer_state",
                    "optimizer_state_tensorpack",
                    "neuron_reset_ledger",
                }
            )
            {
                JsonElement actual = (side == "before" ? report.GetProperty("inputs") : report.GetProperty("outputs"))
                    .EnumerateArray()
                    .Single(artifact =>
                        artifact.GetProperty("name").GetString() == (side == "before" ? role : "next_" + role)
                    );
                ArtifactReference reference = actual.Deserialize<ArtifactReference>()!;
                SnapshotJson.RequireEqual(
                    transition.GetProperty(role),
                    GraphSnapshotBinding.ContentIdentity(reference),
                    role
                );
            }
        }

        using JsonDocument descriptor = JsonDocument.Parse(
            File.ReadAllBytes(context.Apply.OutputPath("next_optimizer_state"))
        );
        Assert.Equal(
            evidence.GetProperty("after").GetProperty("parameter_generation_id").GetString(),
            descriptor.RootElement.GetProperty("parameter_generation_id").GetString()
        );
        Assert.Equal(
            ProtocolJson.CanonicalSha256(JsonSerializer.SerializeToUtf8Bytes(context.Apply.Request["configuration"])),
            descriptor.RootElement.GetProperty("configuration_sha256").GetString()
        );
        Assert.Empty(provenance.GetProperty("snapshots").EnumerateArray());
    }
}
