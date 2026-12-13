using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Threading.Tasks;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1;
using Kamerton.Optimized.Runner;
using Kamerton.Optimized.Runner.Forward;
using Kamerton.Optimized.Tests.Forward;
using Kamerton.SnapshotArtifacts;
using Kamerton.TensorPack;
using Xunit;

namespace Kamerton.Optimized.Tests.ApplyOptimizer;

/// <summary>
/// Complete-file authentication and independently decoded inventories cannot stand in for gradient semantics or
/// generation authority.
/// </summary>
public sealed class OptimizedApplyOptimizerPayloadTests
{
    /// <summary>
    /// Even internally consistent producer metadata cannot admit wrong gradient records or nonfinite arithmetic.
    /// </summary>
    [Theory]
    [InlineData("missing", 2, Label = "incomplete-gradient-inventory")]
    [InlineData("shape", 2, Label = "gradient-shape-mismatch")]
    [InlineData("dtype", 2, Label = "gradient-dtype-mismatch")]
    [InlineData("nonfinite", 3, Label = "nonfinite-gradient-value")]
    public async Task ShouldRejectGradientPayloadWhenProducerMetadataAlsoBindsTheDefect(
        string mutation,
        int expectedExit
    )
    {
        // Given: Actual producer evidence, with a deliberate payload defect and fully recomputed artifact/record
        // bindings.
        using OptimizedApplyOptimizerProcessContext context = new();
        Assert.Equal(0, await context.Produce());
        Rewrite(context, mutation);
        Dictionary<string, byte[]> before = context.Consumer.Process.InputBytes();

        // When: The executable independently decodes the supplied gradient TensorPack.
        Assert.Equal(expectedExit, await context.Consumer.Run());

        // Then: The record semantics or finite check fires despite all outer digests agreeing.
        OptimizedForwardFailureTests.RequireNoOutputs(context.Consumer.Process);
        OptimizedForwardOperationTests.RequireInputsUnchanged(before);
    }

    /// <summary>
    /// Equal bytes after all-frozen work do not allow replaying an old gradient against a later transaction generation.
    /// </summary>
    [Fact]
    public async Task ShouldRejectStaleGradientWhenFrozenParametersStillHaveIdenticalBytes()
    {
        // Given: A genuine all-frozen next state paired with its now-stale pre-update gradients.
        using OptimizedApplyOptimizerProcessContext context = new();
        context.Producer.FreezeAll(true);
        context.Consumer.FreezeAll(true);
        Assert.Equal(0, await context.Produce());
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
            string contract = role is "parameters" or "optimizer_state_tensorpack"
                ? OptimizedForwardRequest.TensorPackContract
                : "kamerton:optimizer_state:1.0";
            context.Consumer.WriteArtifact(
                role,
                File.ReadAllBytes(context.Producer.Process.OutputPath("next_" + role)),
                contract
            );
        }

        Assert.Equal(
            File.ReadAllBytes(Path.Combine(context.Producer.Process.DirectoryPath, "parameters")),
            File.ReadAllBytes(Path.Combine(context.Consumer.Process.DirectoryPath, "parameters"))
        );
        Dictionary<string, byte[]> before = context.Consumer.Process.InputBytes();

        // When: A fresh process sees identical parameters but a distinct authenticated optimizer generation.
        Assert.Equal(2, await context.Consumer.Run());

        // Then: Generation mismatch prevents replay and preserves every state input.
        OptimizedForwardFailureTests.RequireNoOutputs(context.Consumer.Process);
        OptimizedForwardOperationTests.RequireInputsUnchanged(before);
    }

    private static void Rewrite(OptimizedApplyOptimizerProcessContext context, string mutation)
    {
        byte[] original = File.ReadAllBytes(context.Producer.Process.OutputPath("gradient_snapshot"));
        TensorPackRecord[] records = TensorPackCodec.ReadTensorPack(
            original,
            TensorPackCodec.HashTensorPack(original),
            new TensorPackResourceBudget((ulong)original.Length, uint.MaxValue, (ulong)original.Length)
        );
        TensorPackRecord first = records[0];
        records = mutation == "missing" ? records[1..] : records;
        if (mutation != "missing")
        {
            byte[] payload = first.Payload.ToArray();
            if (mutation == "nonfinite")
            {
                BitConverter.GetBytes(float.NaN).CopyTo(payload, 0);
            }

            records[0] = new TensorPackRecord(
                first.Name,
                mutation == "dtype" ? ElementDType.BFloat16 : first.DType,
                mutation == "shape" ? [1, (ulong)payload.Length / sizeof(float)] : first.Dimensions,
                mutation == "dtype" ? payload[..(payload.Length / sizeof(ushort))] : payload
            );
        }

        byte[] bytes = TensorPackCodec.WriteTensorPack(records);
        context.Consumer.WriteArtifact("gradient_snapshot", bytes, OptimizedForwardRequest.TensorPackContract);
        ArtifactReference artifact = context.Consumer.ParsedRequest.Inputs.Single(input =>
            input.Name == "gradient_snapshot"
        );
        JsonArray outputs = context.Report["outputs"]!.AsArray();
        int index = outputs.IndexOf(
            outputs.Single(output => output!["name"]!.GetValue<string>() == "gradient_snapshot")
        );
        outputs[index] = JsonSerializer.SerializeToNode(artifact);
        using MemoryStream source = new(bytes, writable: false);
        JsonElement inventory = SnapshotTensorArtifacts.ReadInventory(
            source,
            (ulong)bytes.Length,
            artifact.Sha256,
            new TensorPackResourceBudget((ulong)bytes.Length, uint.MaxValue, (ulong)bytes.Length)
        );
        context.Report["provenance"]!["snapshots"]![0]!["payload_inventory_identity"] = JsonSerializer.SerializeToNode(
            new
            {
                artifact = OptimizedPhaseIdentity.Content(artifact),
                records = inventory,
                records_sha256 = ProtocolJson.CanonicalSha256(JsonSerializer.SerializeToUtf8Bytes(inventory)),
            }
        );
        context.WriteReport();
    }
}
