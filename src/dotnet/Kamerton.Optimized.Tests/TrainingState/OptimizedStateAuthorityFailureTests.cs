using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Threading.Tasks;
using Kamerton.Contracts.V1;
using Kamerton.Optimized.Tests.Forward;
using Kamerton.Optimized.Tests.Reset;
using Kamerton.Optimized.Tests.Train;
using Kamerton.Optimized.Tests.TrainStep;
using Kamerton.TensorPack;
using Xunit;

namespace Kamerton.Optimized.Tests.TrainingState;

/// <summary>
/// Authenticated contradictory reports cannot fall back to bare parameters or publish partial continuation.
/// </summary>
public sealed class OptimizedStateAuthorityFailureTests
{
    /// <summary>
    /// All four state members and the semantic generation must join one successful current-format producer.
    /// </summary>
    [Theory]
    [InlineData("parameters", 2, Label = "foreign-produced-parameters")]
    [InlineData("optimizer_state_tensorpack", 2, Label = "foreign-produced-optimizer")]
    [InlineData("generation", 2, Label = "descriptor-generation-mismatch")]
    [InlineData("unchanged", 2, Label = "frozen-update-still-advances")]
    [InlineData("count", 2, Label = "exact-update-count")]
    [InlineData("evidence", 4, Label = "missing-update-evidence")]
    [InlineData("verb", 2, Label = "non-state-producer")]
    [InlineData("status", 4, Label = "malformed-unsuccessful-producer")]
    [InlineData("stale", 4, Label = "report-digest-mismatch")]
    public async Task ShouldPreserveAllInputsWhenStateProducerReportContradictsCurrentState(
        string mutation,
        int expectedExit
    )
    {
        // Given: An actual all-frozen producer whose report is changed in exactly one authenticated fact.
        using OptimizedTrainStepProcessContext first = new();
        using OptimizedTrainStepProcessContext next = new();
        first.FreezeAll(true);
        Assert.Equal(0, await first.Run());
        next.ContinueFrom(first.Process);
        JsonObject report = JsonNode.Parse(File.ReadAllBytes(first.Process.ReportPath))!.AsObject();
        MutateReport(report, mutation);

        next.WriteArtifact(
            "parameter_state_report",
            ProtocolJson.Canonicalize(Encoding.UTF8.GetBytes(report.ToJsonString())),
            ProtocolConstants.ContractId
        );
        if (mutation == "stale")
        {
            next.Request["inputs"]!
                .AsArray()
                .Single(input => input!["name"]!.GetValue<string>() == "parameter_state_report")!["sha256"] =
                new string('0', 64);
        }
        Dictionary<string, byte[]> inputs = next.Process.InputBytes();

        // When: The ordinary train-step attempts to join the report before any native update.
        Assert.Equal(expectedExit, await next.Run());

        // Then: No next member or gradient escapes, and every input byte survives.
        OptimizedForwardOperationTests.RequireInputsUnchanged(inputs);
        OptimizedForwardFailureTests.RequireNoOutputs(next.Process);
        if (mutation != "stale")
        {
            JsonElement provenance = OptimizedStateAuthorityTestContext.Provenance(next.Process);
            Assert.Empty(provenance.GetProperty("snapshots").EnumerateArray());
            Assert.Equal(JsonValueKind.Null, provenance.GetProperty("update_evidence").ValueKind);
        }
    }

    /// <summary>A direct-reset graph consumer requires the exact event and exact selected primary slices.</summary>
    [Theory]
    [InlineData(false, "forward", Label = "forward-missing-event")]
    [InlineData(false, "backward", Label = "backward-missing-event")]
    [InlineData(true, "forward", Label = "forward-reset-material")]
    [InlineData(true, "backward", Label = "backward-reset-material")]
    public async Task ShouldRefuseGraphWhenResetAuthorityCannotAuthenticateCurrentMaterial(
        bool changeMaterial,
        string verb
    )
    {
        // Given: A successful reset producer with either its event absent or one reauthenticated selected parameter
        // byte changed.
        using OptimizedResetProcessContext first = new();
        using OptimizedTrainStepProcessContext graph = new();
        Assert.Equal(0, await first.State.Run());
        graph.ContinueFrom(first.Process);
        if (changeMaterial)
        {
            ChangeSelectedMaterial(graph);
        }
        else
        {
            JsonArray inputs = graph.Request["inputs"]!.AsArray();
            inputs.Remove(inputs.Single(input => input!["name"]!.GetValue<string>() == "last_reset_event"));
        }
        OptimizedStateAuthorityTestContext.ConfigureGraph(graph, verb);
        Dictionary<string, byte[]> before = graph.Process.InputBytes();

        // When: The ordinary graph consumer authenticates its direct-reset lineage.
        Assert.Equal(2, await graph.Run());

        // Then: It refuses before graph publication without silently adopting a byte-derived generation.
        OptimizedForwardFailureTests.RequireNoOutputs(graph.Process);
        OptimizedForwardOperationTests.RequireInputsUnchanged(before);
    }

    /// <summary>
    /// Multi-step producers require a contiguous authenticated train chain, not merely a plausible final generation.
    /// </summary>
    [Theory]
    [InlineData("valid", 0, Label = "two-step-producer")]
    [InlineData("incoming", 2, Label = "broken-incoming-chain")]
    [InlineData("source", 2, Label = "wrong-original-step-source")]
    [InlineData("loss", 4, Label = "malformed-step-loss")]
    public async Task ShouldRequireContiguousTrainEvidenceWhenAProducedStateContinues(string mutation, int expectedExit)
    {
        // Given: An actual two-step producer and its exact final state, with one optional report contradiction.
        using OptimizedTrainProcessContext first = new(count: 2);
        using OptimizedTrainStepProcessContext next = new();
        Assert.Equal(0, await first.Run());
        next.ContinueFrom(first.Process);
        JsonObject report = JsonNode.Parse(File.ReadAllBytes(first.Process.ReportPath))!.AsObject();
        JsonNode second = report["provenance"]!["train_steps"]![1]!;
        switch (mutation)
        {
            case "incoming":
                second["incoming_parameter_generation_id"] = new string('a', 64);
                break;
            case "source":
                second["input_artifact_identity"]!["sha256"] = new string('0', 64);
                break;
            case "loss":
                second["loss"] = "0";
                break;
        }
        next.WriteArtifact(
            "parameter_state_report",
            ProtocolJson.Canonicalize(Encoding.UTF8.GetBytes(report.ToJsonString())),
            ProtocolConstants.ContractId
        );
        Dictionary<string, byte[]> inputs = next.Process.InputBytes();

        // When: A new ordinary step authenticates the complete producer's final generation.
        Assert.Equal(expectedExit, await next.Run());

        // Then: Only the exact chain continues to count three; contradictions preserve inputs and publish no next
        // state.
        OptimizedForwardOperationTests.RequireInputsUnchanged(inputs);
        if (expectedExit == 0)
        {
            JsonElement update = OptimizedStateAuthorityTestContext
                .Provenance(next.Process)
                .GetProperty("update_evidence");
            Assert.Equal("2", update.GetProperty("before").GetProperty("update_count").GetString());
            Assert.Equal("3", update.GetProperty("after").GetProperty("update_count").GetString());
            Assert.Equal(
                second["outgoing_parameter_generation_id"]!.GetValue<string>(),
                update.GetProperty("before").GetProperty("parameter_generation_id").GetString()
            );
        }
        else
        {
            OptimizedForwardFailureTests.RequireNoOutputs(next.Process);
        }
    }

    private static void MutateReport(JsonObject report, string mutation)
    {
        JsonNode evidence = report["provenance"]!["update_evidence"]!;
        switch (mutation)
        {
            case "parameters":
            case "optimizer_state_tensorpack":
                report["outputs"]!
                    .AsArray()
                    .Single(output => output!["name"]!.GetValue<string>() == "next_" + mutation)!["sha256"] =
                    new string('0', 64);
                break;
            case "generation":
                evidence["after"]!["parameter_generation_id"] = new string('a', 64);
                break;
            case "unchanged":
                evidence["after"]!["parameter_generation_id"] = evidence["before"]![
                    "parameter_generation_id"
                ]!.DeepClone();
                break;
            case "count":
                evidence["after"]!["update_count"] = "2";
                break;
            case "evidence":
                report["provenance"]!["update_evidence"] = null;
                break;
            case "verb":
                report["verb"] = "forward";
                break;
            case "status":
                report["status"] = "failed";
                report["exit_code"] = 1;
                break;
            case "stale":
                break;
            default:
                throw new ArgumentOutOfRangeException(nameof(mutation));
        }
    }

    private static void ChangeSelectedMaterial(OptimizedTrainStepProcessContext context)
    {
        ArtifactReference original = context.ParsedRequest.Inputs.Single(input => input.Name == "parameters");
        byte[] bytes = File.ReadAllBytes(Path.Combine(context.Process.DirectoryPath, original.Path));
        TensorPackRecord[] records =
        [
            .. TensorPackCodec.ReadTensorPack(
                bytes,
                original.Sha256,
                new TensorPackResourceBudget((ulong)bytes.Length, (uint)bytes.Length, (ulong)bytes.Length)
            ),
        ];
        int index = Array.FindIndex(records, record => record.Name == "blocks.00000000.up_projection.weight");
        TensorPackRecord selected = records[index];
        byte[] payload = selected.Payload.ToArray();
        payload[0] ^= 1;
        records[index] = new TensorPackRecord(selected.Name, selected.DType, selected.Dimensions, payload);
        context.Process.WritePack("parameters", records);
        ArtifactReference current = context.ParsedRequest.Inputs.Single(input => input.Name == "parameters");
        JsonObject report = JsonNode
            .Parse(File.ReadAllBytes(Path.Combine(context.Process.DirectoryPath, "parameter_state_report")))!
            .AsObject();
        JsonNode output = report["outputs"]!
            .AsArray()
            .Single(output => output!["name"]!.GetValue<string>() == "next_parameters")!;
        output["sha256"] = current.Sha256;
        output["byte_count"] = current.ByteCount;
        context.WriteArtifact(
            "parameter_state_report",
            ProtocolJson.Canonicalize(Encoding.UTF8.GetBytes(report.ToJsonString())),
            ProtocolConstants.ContractId
        );
    }
}
