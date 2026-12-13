using System;
using System.Collections.Generic;
using System.IO;
using System.Numerics;
using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Threading.Tasks;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Optimized.Runner.Executions;
using Kamerton.Optimized.Runner.Training;
using Kamerton.Optimized.Tests.Forward;
using Kamerton.Optimized.Tests.TrainingState;
using Kamerton.Optimized.Tests.TrainStep;
using Xunit;

namespace Kamerton.Optimized.Tests.Reset;

/// <summary>
/// Actual executable reset output and action authority against the existing optimized native transaction.
/// </summary>
public sealed class OptimizedResetOperationTests
{
    /// <summary>
    /// Each admitted storage/optimizer route publishes the actual native event and complete state without an optimizer
    /// update.
    /// </summary>
    [Theory]
    [InlineData(false, false, Label = "fp32-adam")]
    [InlineData(true, false, Label = "bf16-adam")]
    [InlineData(false, true, Label = "fp32-q8")]
    [InlineData(true, true, Label = "bf16-q8")]
    public async Task ShouldMatchNativeResetWhenExecutablePublishesFiveAtomicMembers(bool bfloat16, bool hybrid)
    {
        // Given: Exact initial state, a null workload and two authenticated ordered coordinates.
        using OptimizedResetProcessContext context = new(bfloat16, hybrid);
        Dictionary<string, byte[]> before = context.Process.InputBytes();

        // When: The built apphost executes one actual reset action.
        Assert.Equal(0, await context.State.Run());

        // Then: Every native state/event byte and its request/lineage authority survive publication exactly.
        if (bfloat16)
        {
            RequireNative<BFloat16>(context);
        }
        else
        {
            RequireNative<float>(context);
        }

        OptimizedForwardOperationTests.RequireInputsUnchanged(before);
    }

    /// <summary>
    /// Reset action identity binds the whole authenticated envelope, unlike training phase-content identity.
    /// </summary>
    [Fact]
    public async Task ShouldSeparateActionsWhenRequestIdentityChangesButMaterialIsIdentical()
    {
        // Given: Identical reset sources with one relocated replay and one distinct request-local action.
        using OptimizedResetProcessContext first = new();
        using OptimizedResetProcessContext replay = new();
        using OptimizedResetProcessContext other = new();
        other.Request["request_id"] = "another-reset-action";

        // When: Each actual process resets the same initial coordinate generations.
        Assert.Equal(0, await first.State.Run());
        Assert.Equal(0, await replay.State.Run());
        Assert.Equal(0, await other.State.Run());

        // Then: Exact replay reproduces all bytes, while different action authority changes generation but not
        // material.
        foreach (
            string role in new[]
            {
                "next_parameters",
                "next_optimizer_state",
                "next_optimizer_state_tensorpack",
                "next_neuron_reset_ledger",
                "neuron_reset_event",
            }
        )
        {
            Assert.Equal(
                File.ReadAllBytes(first.Process.OutputPath(role)),
                File.ReadAllBytes(replay.Process.OutputPath(role))
            );
        }

        Assert.Equal(
            File.ReadAllBytes(first.Process.OutputPath("next_parameters")),
            File.ReadAllBytes(other.Process.OutputPath("next_parameters"))
        );
        NeuronResetEvent firstEvent = Event(first);
        NeuronResetEvent otherEvent = Event(other);
        Assert.NotEqual(firstEvent.ActionIdentitySha256, otherEvent.ActionIdentitySha256);
        Assert.NotEqual(firstEvent.PostParameterGenerationId, otherEvent.PostParameterGenerationId);
        Assert.Equal(
            firstEvent.PostNeuronResetGenerationLedgerSha256,
            otherEvent.PostNeuronResetGenerationLedgerSha256
        );
    }

    /// <summary>
    /// A real optimizer-update producer can feed reset without replacing its four authenticated state members.
    /// </summary>
    [Theory]
    [InlineData(false, false, Label = "fp32-adam-after-update")]
    [InlineData(true, true, Label = "bf16-q8-after-update")]
    public async Task ShouldMatchNativeResetWhenOptimizerProducerStateIsConsumed(bool bfloat16, bool hybrid)
    {
        // Given: One completed ordinary update and a reset request over its exact outputs and report.
        using OptimizedTrainStepProcessContext producer = new(bfloat16, hybrid);
        using OptimizedResetProcessContext reset = new(bfloat16, hybrid);
        Assert.Equal(0, await producer.Run());
        reset.State.ContinueFrom(producer.Process);
        Dictionary<string, byte[]> inputs = reset.Process.InputBytes();

        // When: The actual reset process adopts that later generation.
        Assert.Equal(0, await reset.State.Run());

        // Then: Four state bytes and the event equal native continuation; no source byte is changed.
        if (bfloat16)
        {
            RequireNative<BFloat16>(reset);
        }
        else
        {
            RequireNative<float>(reset);
        }
        OptimizedForwardOperationTests.RequireInputsUnchanged(inputs);
    }

    private static void RequireNative<TStorage>(OptimizedResetProcessContext context)
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        OptimizedTrainingState<TStorage> native = OptimizedStateAuthorityTestContext.Resume<TStorage>(context.State);
        OptimizedTrainingSnapshot<TStorage> before = native.Snapshot;
        byte[] request = File.ReadAllBytes(Path.Combine(context.Process.DirectoryPath, "request.json"));
        string requestSha256 = Convert.ToHexStringLower(SHA256.HashData(request));
        _ = native.ResetNeurons([new NeuronCoordinate(0, 0), new NeuronCoordinate(0, 1)], requestSha256, null);
        using OptimizedExecutionCheckpoint expected = native.DumpCheckpoint();
        OptimizedOperationTestAssertions.RequireCheckpointOutputs(context.Process.OutputPath, expected);

        Assert.Equal(
            expected.LastResetEventPayload.ToArray(),
            File.ReadAllBytes(context.Process.OutputPath("neuron_reset_event"))
        );
        Assert.Equal(before.OptimizerState.CohortAges.UpdateCount, expected.UpdateCount);
        Assert.NotEqual(before.Parameters.ParameterGenerationId, expected.ParameterGenerationId);
        Assert.NotEqual(native.Snapshot.Parameters.Fingerprint.Value, expected.ParameterGenerationId.Value);
        RequireEvent(
            context,
            before.Parameters.ParameterGenerationId.Value,
            expected.ParameterGenerationId.Value,
            requestSha256
        );
        RequireReport(context, before.SourceConfigurationSha256, requestSha256);
    }

    private static void RequireEvent(OptimizedResetProcessContext context, string before, string after, string action)
    {
        NeuronResetEvent value = Event(context);
        Assert.Equal(action, value.ActionIdentitySha256);
        Assert.Null(value.PolicyIdentitySha256);
        Assert.Equal(before, value.PreParameterGenerationId);
        Assert.Equal(after, value.PostParameterGenerationId);
        Assert.Equal(2, value.SelectedSlices.Count);
        Assert.All(value.SelectedSlices, slice => Assert.Equal(1, slice.NeuronResetGeneration));
        JsonObject projection = JsonNode
            .Parse(File.ReadAllBytes(context.Process.OutputPath("neuron_reset_event")))!
            .AsObject();
        Assert.Equal(
            NeuronResetMaterialContract.PrngSemanticsId,
            projection["spec_versions"]!["neuron_reset_prng"]!.GetValue<string>()
        );
        Assert.True(projection.Remove("post_parameter_generation_id"));
        using IncrementalHash digest = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        digest.AppendData("kamerton.dotnet_optimized.reset-generation/v1\0"u8);
        digest.AppendData(ProtocolJson.Canonicalize(JsonSerializer.SerializeToUtf8Bytes(projection)));
        Assert.Equal(after, Convert.ToHexStringLower(digest.GetHashAndReset()));
    }

    private static void RequireReport(
        OptimizedResetProcessContext context,
        string sourceConfiguration,
        string requestSha256
    )
    {
        using JsonDocument document = JsonDocument.Parse(File.ReadAllBytes(context.Process.ReportPath));
        JsonElement report = document.RootElement;
        Assert.Equal("success", report.GetProperty("status").GetString());
        Assert.Equal(0, report.GetProperty("exit_code").GetInt32());
        Assert.Equal(requestSha256, report.GetProperty("request_sha256").GetString());
        Assert.Equal(5, report.GetProperty("outputs").GetArrayLength());
        JsonElement provenance = report.GetProperty("provenance");
        Assert.Equal(sourceConfiguration, provenance.GetProperty("source_state_configuration_sha256").GetString());
        Assert.Equal(JsonValueKind.Null, provenance.GetProperty("update_evidence").ValueKind);
        Assert.Empty(provenance.GetProperty("snapshots").EnumerateArray());
        Assert.Empty(provenance.GetProperty("train_steps").EnumerateArray());
        OptimizedOperationTestAssertions.RequireReportOutputs(report, context.Process.OutputPath);
    }

    private static NeuronResetEvent Event(OptimizedResetProcessContext context)
    {
        byte[] bytes = File.ReadAllBytes(context.Process.OutputPath("neuron_reset_event"));
        return NeuronResetEventCodec.Decode(bytes, NeuronResetEventCodec.Hash(bytes));
    }
}
