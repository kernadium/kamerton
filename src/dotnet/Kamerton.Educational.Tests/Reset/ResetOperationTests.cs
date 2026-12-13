using System;
using System.IO;
using System.Text.Json;
using System.Threading.Tasks;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Educational.Runner.Executions;
using Kamerton.Educational.Tests.ApplyOptimizer;
using Kamerton.Educational.Tests.Backward;
using Xunit;

namespace Kamerton.Educational.Tests.Reset;

/// <summary>
/// Real reset producers bind actual state, event and historical lineage through ordinary executable commands.
/// </summary>
public sealed class ResetOperationTests
{
    /// <summary>Event fields describe exactly the executed request and the jointly published native state.</summary>
    [Theory]
    [InlineData(false, false, Label = "fp32-adamw32")]
    [InlineData(false, true, Label = "fp32-q8")]
    [InlineData(true, false, Label = "bf16-adamw32")]
    [InlineData(true, true, Label = "bf16-q8")]
    public async Task ShouldPublishOneNativeEventWhenResettingAuthenticatedInitialState(bool bfloat16, bool hybrid)
    {
        // Given: Complete initialized state, its exact record and one explicit request-local coordinate.
        using ApplyOptimizerTestContext source = new(bfloat16, hybrid);
        using ResetOperationTestContext reset = new(source);

        // When: The shipped reset command executes one action without forward, backward or optimizer update.
        BackwardCacheTestContext.RequireSuccess(reset.Context, await reset.Run());

        // Then: The native event, parameter/ledger joins and request-derived action identity match the published bytes.
        reset.Context.RequireUnchangedInputs();
        using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(reset.Context.ReportPath));
        using JsonDocument before = JsonDocument.Parse(
            File.ReadAllBytes(Path.Combine(reset.Context.DirectoryPath, "optimizer_state"))
        );
        using JsonDocument after = JsonDocument.Parse(
            File.ReadAllBytes(reset.Context.OutputPath("next_optimizer_state"))
        );
        byte[] eventBytes = File.ReadAllBytes(reset.Context.OutputPath("neuron_reset_event"));
        using JsonDocument eventDocument = JsonDocument.Parse(eventBytes);
        Assert.Equal(
            NeuronResetMaterialContract.PrngSemanticsId,
            eventDocument.RootElement.GetProperty("spec_versions").GetProperty("neuron_reset_prng").GetString()
        );
        NeuronResetEvent actual = NeuronResetEventCodec.Decode(
            eventBytes,
            Artifact(report.RootElement, "outputs", "neuron_reset_event").GetProperty("sha256").GetString()!
        );
        Assert.Equal(report.RootElement.GetProperty("request_sha256").GetString(), actual.ActionIdentitySha256);
        Assert.Null(actual.PolicyIdentitySha256);
        Assert.Equal(
            before.RootElement.GetProperty("parameter_generation_id").GetString(),
            actual.PreParameterGenerationId
        );
        Assert.Equal(
            after.RootElement.GetProperty("parameter_generation_id").GetString(),
            actual.PostParameterGenerationId
        );
        Assert.NotEqual(actual.PreParameterGenerationId, actual.PostParameterGenerationId);
        Assert.Equal(
            Artifact(report.RootElement, "inputs", "initialization_record").GetProperty("sha256").GetString(),
            actual.InitializationEventIdentitySha256
        );
        Assert.Equal(
            Artifact(report.RootElement, "inputs", "neuron_reset_ledger").GetProperty("sha256").GetString(),
            actual.PreNeuronResetGenerationLedgerSha256
        );
        Assert.Equal(
            Artifact(report.RootElement, "outputs", "next_neuron_reset_ledger").GetProperty("sha256").GetString(),
            actual.PostNeuronResetGenerationLedgerSha256
        );
        Assert.Equal(1, Assert.Single(actual.SelectedSlices).NeuronResetGeneration);
        Assert.Equal(5, report.RootElement.GetProperty("outputs").GetArrayLength());
        Assert.Equal(
            JsonValueKind.Null,
            report.RootElement.GetProperty("provenance").GetProperty("update_evidence").ValueKind
        );
        Assert.Equal(
            source.SourceConfigurationSha256,
            report.RootElement.GetProperty("provenance").GetProperty("source_state_configuration_sha256").GetString()
        );
        _ = source.Native.ResetNeurons([new NeuronCoordinate(0, 0)], actual.ActionIdentitySha256);
        using EducationalExecutionCheckpoint expected = source.Native.DumpState();
        using Stream parameters = expected.OpenParameters();
        using Stream optimizer = expected.OpenOptimizerState();
        using Stream ledger = expected.OpenGenerationLedger();
        Assert.Equal(0UL, expected.UpdateCount);
        Assert.Equal(expected.LastResetEventPayload.ToArray(), eventBytes);
        Assert.Equal(
            ApplyOptimizerTestContext.ReadAll(parameters),
            File.ReadAllBytes(reset.Context.OutputPath("next_parameters"))
        );
        Assert.Equal(
            ApplyOptimizerTestContext.ReadAll(optimizer),
            File.ReadAllBytes(reset.Context.OutputPath("next_optimizer_state_tensorpack"))
        );
        Assert.Equal(
            ApplyOptimizerTestContext.ReadAll(ledger),
            File.ReadAllBytes(reset.Context.OutputPath("next_neuron_reset_ledger"))
        );
    }

    /// <summary>
    /// Later apply changes freshness but retains its historical event; a subsequent reset consumes, never replays, that
    /// lineage.
    /// </summary>
    [Theory]
    [InlineData(false, Label = "adamw32-ordinary")]
    [InlineData(true, Label = "q8-ordinary")]
    public async Task ShouldContinueResetHistoryWhenResetConsumesAnActualUpdatedState(bool hybrid)
    {
        // Given: Actual reset -> backward -> apply outputs with their retained historical reset event.
        using ApplyOptimizerTestContext first = new(hybrid: hybrid, reset: true);
        await first.Prepare();
        BackwardCacheTestContext.RequireSuccess(first.Apply, await first.Run());
        using ApplyOptimizerTestContext next = new(hybrid: hybrid);
        next.ContinueFrom(first);
        using ResetOperationTestContext reset = new(next);
        using JsonDocument incoming = JsonDocument.Parse(
            File.ReadAllBytes(Path.Combine(reset.Context.DirectoryPath, "optimizer_state"))
        );
        using JsonDocument historical = JsonDocument.Parse(
            File.ReadAllBytes(Path.Combine(reset.Context.DirectoryPath, "last_reset_event"))
        );
        Assert.NotEqual(
            historical.RootElement.GetProperty("post_parameter_generation_id").GetString(),
            incoming.RootElement.GetProperty("parameter_generation_id").GetString()
        );

        // When: A second real reset consumes that exact state, then its new report/event feeds another backward and
        // apply.
        BackwardCacheTestContext.RequireSuccess(reset.Context, await reset.Run());
        next.ContinueFromReset(reset.Context);
        await next.Prepare();
        BackwardCacheTestContext.RequireSuccess(next.Apply, await next.Run());

        // Then: No historical action was replayed, update count advances only for apply, and reset generations advance
        // once.
        reset.Context.RequireUnchangedInputs();
        next.Apply.RequireUnchangedInputs();
        using JsonDocument resetEvent = JsonDocument.Parse(
            File.ReadAllBytes(reset.Context.OutputPath("neuron_reset_event"))
        );
        Assert.Equal(
            incoming.RootElement.GetProperty("parameter_generation_id").GetString(),
            resetEvent.RootElement.GetProperty("pre_parameter_generation_id").GetString()
        );
        Assert.Equal(
            2,
            resetEvent.RootElement.GetProperty("selected_slices")[0].GetProperty("neuron_reset_generation").GetInt32()
        );
        using JsonDocument applied = JsonDocument.Parse(File.ReadAllBytes(next.Apply.ReportPath));
        JsonElement evidence = applied.RootElement.GetProperty("provenance").GetProperty("update_evidence");
        Assert.Equal("1", evidence.GetProperty("before").GetProperty("update_count").GetString());
        Assert.Equal("2", evidence.GetProperty("after").GetProperty("update_count").GetString());
        Assert.Equal(
            File.ReadAllBytes(reset.Context.OutputPath("next_neuron_reset_ledger")),
            File.ReadAllBytes(next.Apply.OutputPath("next_neuron_reset_ledger"))
        );
        Assert.Equal(
            File.ReadAllBytes(reset.Context.OutputPath("neuron_reset_event")),
            File.ReadAllBytes(Path.Combine(next.Apply.DirectoryPath, "last_reset_event"))
        );
    }

    private static JsonElement Artifact(JsonElement report, string side, string name)
    {
        foreach (JsonElement artifact in report.GetProperty(side).EnumerateArray())
        {
            if (artifact.GetProperty("name").GetString() == name)
            {
                return artifact;
            }
        }

        throw new InvalidOperationException("Expected actual report artifact is absent.");
    }
}
