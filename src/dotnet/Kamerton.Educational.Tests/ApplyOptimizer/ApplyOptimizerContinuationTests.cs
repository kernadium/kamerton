using System;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Threading.Tasks;
using Kamerton.Contracts.V1;
using Kamerton.Educational.Optimizer;
using Kamerton.Educational.Tests.Backward;
using Kamerton.Educational.Tests.Runner;
using Xunit;

namespace Kamerton.Educational.Tests.ApplyOptimizer;

/// <summary>
/// Actual apply/backward/apply processes retain later-generation authority even when every parameter bit is frozen.
/// </summary>
public sealed class ApplyOptimizerContinuationTests
{
    /// <summary>
    /// Ordinary backward consumes the actual prior state producer, never a re-fingerprinted generation.
    /// </summary>
    [Theory]
    [InlineData(false, false, Label = "fp32-adamw32-ordinary")]
    [InlineData(true, false, Label = "bf16-adamw32-ordinary")]
    [InlineData(false, true, Label = "fp32-q8-ordinary")]
    [InlineData(true, true, Label = "bf16-q8-ordinary")]
    public async Task ShouldContinueExactFrozenStateWhenItsActualProducerReportIsSupplied(bool bfloat16, bool hybrid)
    {
        // Given: An actual first apply with every cohort frozen and a separate next invocation consuming all four
        // outputs.
        using ApplyOptimizerTestContext first = new(bfloat16, hybrid);
        using ApplyOptimizerTestContext next = new(bfloat16, hybrid);
        FreezeAll(first);
        await first.Prepare();
        BackwardCacheTestContext.RequireSuccess(first.Apply, await first.Run());
        next.ContinueFrom(first);
        FreezeAll(next);

        // When: Later parameters run through ordinary backward, then one more apply.
        await next.Prepare();
        BackwardCacheTestContext.RequireSuccess(next.Apply, await next.Run());

        // Then: The producer's exact saved generation crosses each process, while repeated frozen updates retain
        // parameter bytes.
        first.Apply.RequireUnchangedInputs();
        using JsonDocument firstReport = JsonDocument.Parse(File.ReadAllBytes(first.Apply.ReportPath));
        using JsonDocument nextReport = JsonDocument.Parse(File.ReadAllBytes(next.Apply.ReportPath));
        using JsonDocument backward = JsonDocument.Parse(File.ReadAllBytes(next.Backward.ReportPath));
        JsonElement prior = firstReport.RootElement.GetProperty("provenance").GetProperty("update_evidence");
        JsonElement update = nextReport.RootElement.GetProperty("provenance").GetProperty("update_evidence");
        string generation = prior.GetProperty("after").GetProperty("parameter_generation_id").GetString()!;
        Assert.NotEqual(prior.GetProperty("before").GetProperty("parameter_generation_id").GetString(), generation);
        Assert.Equal(generation, update.GetProperty("before").GetProperty("parameter_generation_id").GetString());
        Assert.Equal(
            generation,
            backward
                .RootElement.GetProperty("provenance")
                .GetProperty("snapshots")[0]
                .GetProperty("parameter_generation_id")
                .GetString()
        );
        Assert.NotEqual(generation, update.GetProperty("after").GetProperty("parameter_generation_id").GetString());
        Assert.Equal("1", update.GetProperty("before").GetProperty("update_count").GetString());
        Assert.Equal("2", update.GetProperty("after").GetProperty("update_count").GetString());
        Assert.Equal(
            File.ReadAllBytes(Path.Combine(first.Apply.DirectoryPath, "parameters")),
            File.ReadAllBytes(next.Apply.OutputPath("next_parameters"))
        );
    }

    /// <summary>Matching bytes alone cannot recover later transaction authority from a bare graph capture.</summary>
    [Fact]
    public async Task ShouldRefuseLaterGradientAdoptionWhenOnlyBareFrozenParameterBytesAreSupplied()
    {
        // Given: One actual frozen state update whose parameter bytes still match initialization exactly.
        using ApplyOptimizerTestContext first = new();
        using ApplyOptimizerTestContext next = new();
        FreezeAll(first);
        await first.Prepare();
        BackwardCacheTestContext.RequireSuccess(first.Apply, await first.Run());
        next.ContinueFrom(first, includeAuthority: false);
        await next.Prepare();

        // When: Graph-only captured gradients are offered to a distinct later state generation.
        RunnerProcessParityTests.ProcessResult result = await next.Run();

        // Then: The executable refuses the generation mismatch, without publishing or modifying state.
        Assert.Equal(2, result.ExitCode);
        next.Apply.RequireUnchangedInputs();
        using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(next.Apply.ReportPath));
        Assert.Empty(report.RootElement.GetProperty("outputs").EnumerateArray());
        Assert.Equal(
            JsonValueKind.Null,
            report.RootElement.GetProperty("provenance").GetProperty("update_evidence").ValueKind
        );
    }

    internal static void FreezeAll(ApplyOptimizerTestContext context)
    {
        OptimizerCohortLayout layout = OptimizerCohortLayout.Create(ParameterShapePlan.Create(context.Model));
        context.WriteFreeze([
            .. Enumerable
                .Range(0, checked((int)layout.CohortCount))
                .Select(value => value.ToString(CultureInfo.InvariantCulture)),
        ]);
    }

    /// <summary>A supplied contradictory producer never falls back to bare parameter fingerprint capture.</summary>
    [Theory]
    [InlineData("unchanged-generation", 2, Label = "successful-update-must-advance-generation")]
    [InlineData("parameter-content", 2, Label = "exact-produced-parameter-content")]
    [InlineData("step-count", 2, Label = "exact-one-update")]
    [InlineData("missing-evidence", 4, Label = "complete-update-evidence")]
    [InlineData("orphan-reset", 2, Label = "no-reset-event-for-update-producer")]
    public async Task ShouldPublishNoGraphArtifactsWhenSuppliedStateAuthorityIsContradictory(
        string mutation,
        int expectedExit
    )
    {
        // Given: An actual successful frozen producer and one authenticated contradiction in its supplied report.
        using ApplyOptimizerTestContext first = new();
        using ApplyOptimizerTestContext next = new();
        FreezeAll(first);
        await first.Prepare();
        BackwardCacheTestContext.RequireSuccess(first.Apply, await first.Run());
        next.ContinueFrom(first);
        JsonObject producer = JsonNode.Parse(File.ReadAllBytes(first.Apply.ReportPath))!.AsObject();
        JsonNode evidence = producer["provenance"]!["update_evidence"]!;
        switch (mutation)
        {
            case "unchanged-generation":
                evidence["after"]!["parameter_generation_id"] = evidence["before"]![
                    "parameter_generation_id"
                ]!.DeepClone();
                break;
            case "parameter-content":
                producer["outputs"]!
                    .AsArray()
                    .Single(output => output!["name"]!.GetValue<string>() == "next_parameters")!["sha256"] = new string(
                    '0',
                    64
                );
                break;
            case "step-count":
                evidence["after"]!["update_count"] = "2";
                break;
            case "missing-evidence":
                producer["provenance"]!["update_evidence"] = null;
                break;
            case "orphan-reset":
                next.Backward.WriteArtifact("last_reset_event", [1], ProtocolConstants.ContractId, "application/json");
                break;
            default:
                throw new ArgumentOutOfRangeException(nameof(mutation));
        }

        next.Backward.WriteArtifact(
            "parameter_state_report",
            ProtocolJson.Canonicalize(Encoding.UTF8.GetBytes(producer.ToJsonString())),
            ProtocolConstants.ContractId,
            "application/json"
        );
        next.Backward.SaveRequest();

        // When: The actual graph process admits the supplied authority before creating its private forward state.
        RunnerProcessParityTests.ProcessResult result = await RunnerProcessParityTests.RunBuiltAppHost(
            next.Backward.DirectoryPath,
            "backward",
            BackwardCacheTestContext.FixtureEnvironment
        );

        // Then: Every contradiction refuses, all input bytes survive, and neither graph artifact is published.
        Assert.Equal(expectedExit, result.ExitCode);
        next.Backward.RequireUnchangedInputs();
        using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(next.Backward.ReportPath));
        Assert.Empty(report.RootElement.GetProperty("outputs").EnumerateArray());
        Assert.False(File.Exists(next.Backward.OutputPath("backward_output")));
        Assert.False(File.Exists(next.Backward.OutputPath("gradient_snapshot")));
    }
}
