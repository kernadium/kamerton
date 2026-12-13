using System;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Threading.Tasks;
using Kamerton.Contracts.V1;
using Kamerton.TestSupport.Runner;
using Xunit;

namespace Kamerton.TestSupport.ActivationCache;

/// <summary>
/// Cache consumers (written once, run against each engine) authenticate original evidence and never publish
/// partial output on contradiction or format failure.
/// </summary>
public abstract class ActivationCacheFailureSuite
{
    /// <summary>The engine whose cache consumers these tests run; each test project supplies one adapter.</summary>
    internal abstract ActivationCacheEngine Engine { get; }

    /// <summary>
    /// Authenticated malformed or contradictory producer claims refuse before retained cache adoption.
    /// </summary>
    [Theory]
    [InlineData("version", false, 4, Label = "backward-unsupported-report-version")]
    [InlineData("version", true, 4, Label = "dump-unsupported-report-version")]
    [InlineData("producer-verb", false, 2, Label = "backward-no-recursive-dump-report")]
    [InlineData("producer-verb", true, 2, Label = "dump-no-recursive-dump-report")]
    [InlineData("snapshot-type", false, 4, Label = "backward-numeric-discriminator")]
    [InlineData("snapshot-type", true, 4, Label = "dump-numeric-discriminator")]
    [InlineData("input-name", false, 4, Label = "backward-null-input-name")]
    [InlineData("input-name", true, 4, Label = "dump-null-input-name")]
    [InlineData("inventory", false, 2, Label = "backward-inventory-contradiction")]
    [InlineData("inventory", true, 2, Label = "dump-inventory-contradiction")]
    [InlineData("execution", false, 2, Label = "backward-producer-execution-contradiction")]
    [InlineData("execution", true, 2, Label = "dump-producer-execution-contradiction")]
    [InlineData("producer", false, 2, Label = "backward-different-producer-build")]
    [InlineData("producer", true, 2, Label = "dump-different-source-commit")]
    [InlineData("build", true, 2, Label = "dump-different-actual-build")]
    [InlineData("engine", true, 2, Label = "dump-self-consistent-other-engine")]
    [InlineData("storage", true, 2, Label = "dump-self-consistent-other-storage")]
    [InlineData("configuration", false, 2, Label = "backward-different-complete-configuration")]
    [InlineData("generation", false, 2, Label = "backward-stale-generation")]
    [InlineData("fingerprint", false, 2, Label = "backward-wrong-parameter-fingerprint")]
    [InlineData("parameter-inventory", false, 2, Label = "backward-wrong-parameter-inventory")]
    [InlineData("protocol-semantic", false, 2, Label = "backward-protocol-semantic")]
    [InlineData("protocol-semantic", true, 2, Label = "dump-protocol-semantic")]
    [InlineData("graph-semantic", false, 2, Label = "backward-graph-semantic")]
    [InlineData("graph-semantic", true, 2, Label = "dump-graph-semantic")]
    [InlineData("cache-format", false, 2, Label = "backward-cache-format")]
    [InlineData("cache-format", true, 2, Label = "dump-cache-format")]
    public async Task ShouldRejectCacheWhenAuthenticatedProducerJoinIsInvalid(
        string mutation,
        bool dump,
        int expectedExit
    )
    {
        // Given: Actual immutable cache bytes and one reauthenticated malformed or contradictory producer claim.
        using IActivationCacheProcessContext producer = Engine.Create();
        using IActivationCacheProcessContext consumer = Engine.Create();
        producer.DeclareOutput("activation_cache");
        await Engine.RunProducer(producer);
        if (dump)
        {
            Engine.ConfigureDump(consumer, producer);
        }
        else
        {
            Engine.ConfigureCached(consumer, producer, producer);
        }

        JsonObject report = JsonNode.Parse(File.ReadAllBytes(producer.ReportPath))!.AsObject();
        ActivationCacheReportMutations.Mutate(report, mutation);
        consumer.WriteArtifact(
            "activation_cache_report",
            ProtocolJson.Canonicalize(JsonSerializer.SerializeToUtf8Bytes(report)),
            ProtocolConstants.ContractId,
            "application/json"
        );

        // When: The real byte-only or numerical consumer checks the authenticated producer evidence.
        int exit = await Engine.RunConsumer(consumer);

        // Then: The exact format/contradiction classification publishes no cache or gradients.
        Assert.Equal(expectedExit, exit);
        Assert.All(consumer.Request["expected_outputs"]!.AsArray(), output =>
            Assert.False(File.Exists(consumer.OutputPath(output!["name"]!.GetValue<string>())))
        );
        Assert.Equal(
            File.ReadAllBytes(producer.OutputPath("activation_cache")),
            File.ReadAllBytes(Path.Combine(consumer.DirectoryPath, "activation_cache"))
        );
    }

    /// <summary>Unknown command names are rejected by the CLI parser, not accepted as operation aliases.</summary>
    [Theory]
    [InlineData("dump-weights", Label = "unknown-weights")]
    [InlineData("dump-gradients", Label = "unknown-gradients")]
    [InlineData("benchmark", Label = "unknown-benchmark")]
    public async Task ShouldRejectUnknownVerbWhenActualExecutableParsesInvocation(string verb)
    {
        // Given: A well-formed request whose command name is not in the ordinary roster.
        using IActivationCacheProcessContext positive = Engine.Create();
        await Engine.RunProducer(positive);
        using IActivationCacheProcessContext consumer = Engine.Create();
        consumer.Request["verb"] = verb;

        // When: The actual parser receives the unknown command.
        int exit = await Engine.RunConsumer(consumer);

        // Then: It is an unknown usage failure and dispatch publishes no report or artifact.
        Assert.Equal(2, exit);
        Assert.False(File.Exists(consumer.ReportPath));
        Assert.All(consumer.Request["expected_outputs"]!.AsArray(), output =>
            Assert.False(File.Exists(consumer.OutputPath(output!["name"]!.GetValue<string>())))
        );
    }

    /// <summary>
    /// Unknown commands cannot enter a resident batch through its ordinary dispatch admission boundary.
    /// </summary>
    [Theory]
    [InlineData("dump-weights", Label = "batch-unknown-weights")]
    [InlineData("dump-gradients", Label = "batch-unknown-gradients")]
    [InlineData("benchmark", Label = "batch-unknown-benchmark")]
    public void ShouldRejectUnknownVerbWhenBatchDispatchRequestIsConstructed(string verb)
    {
        // Given: A lawful ordinary dispatch request, accepted as the adjacent positive control.
        using IBatchDispatchFixture fixture = Engine.OpenBatchDispatch();
        EngineRequest original = fixture.OriginalRequest;
        EngineRequest unknown = new(
            original.ContractId,
            original.RequestId,
            verb,
            original.OutputDirectory,
            original.RequestedExecution,
            original.AllowSubstitution,
            original.Configuration,
            original.Inputs,
            original.ExpectedOutputs
        );
        EngineRequest admitted = fixture.Admit(original.Verb, original);

        // When: A matching unknown invocation is wrapped for resident batch dispatch.
        Exception? refused = Record.Exception(() => fixture.Admit(verb, unknown));

        // Then: No batch item was admitted or dispatched, and no report was published.
        Assert.Same(original, admitted);
        Assert.IsType<ArgumentException>(refused);
        Assert.False(File.Exists(fixture.ReportPath));
    }

    /// <summary>
    /// Byte authentication and create-once publication preserve immutable inputs and preexisting destinations.
    /// </summary>
    [Theory]
    [InlineData(false, false, Label = "backward-authenticated-corrupt-payload")]
    [InlineData(true, false, Label = "dump-authenticated-corrupt-payload")]
    [InlineData(false, true, Label = "backward-late-output-conflict")]
    [InlineData(true, true, Label = "dump-output-conflict")]
    public async Task ShouldPublishNothingWhenCacheBytesOrFinalDestinationFail(bool dump, bool conflict)
    {
        // Given: A real cache followed by either a reauthenticated corrupt payload or a caller-owned final destination.
        using IActivationCacheProcessContext producer = Engine.Create();
        using IActivationCacheProcessContext consumer = Engine.Create();
        producer.DeclareOutput("activation_cache");
        await Engine.RunProducer(producer);
        if (dump)
        {
            Engine.ConfigureDump(consumer, producer);
        }
        else
        {
            Engine.ConfigureCached(consumer, producer, producer);
        }

        string destination = consumer.OutputPath(dump ? "activation_cache" : "backward_output");
        byte[] cache = File.ReadAllBytes(Path.Combine(consumer.DirectoryPath, "activation_cache"));
        if (conflict)
        {
            File.WriteAllBytes(destination, [0x12, 0x34]);
        }
        else
        {
            cache[^1] ^= 1;
            consumer.WriteArtifact("activation_cache", cache, Engine.TensorPackContract, Engine.TensorPackMediaType);
            string digest = consumer.Request["inputs"]!
                .AsArray()
                .Single(input => input!["name"]!.GetValue<string>() == "activation_cache")![
                "sha256"
            ]!.GetValue<string>();
            JsonObject report = JsonNode.Parse(File.ReadAllBytes(producer.ReportPath))!.AsObject();
            report["outputs"]!.AsArray().Single(output => output!["name"]!.GetValue<string>() == "activation_cache")![
                "sha256"
            ] = digest;
            report["provenance"]!["snapshots"]![0]!["payload_inventory_identity"]!["artifact"]!["sha256"] = digest;
            consumer.WriteArtifact(
                "activation_cache_report",
                ProtocolJson.Canonicalize(JsonSerializer.SerializeToUtf8Bytes(report)),
                ProtocolConstants.ContractId,
                "application/json"
            );
        }

        // When: Authentication or final publication encounters the exact staged failure.
        int exit = await Engine.RunConsumer(consumer);

        // Then: The request fails with no new output, no changed cache bytes and no overwritten destination.
        Assert.Equal(4, exit);
        Assert.Equal(cache, File.ReadAllBytes(Path.Combine(consumer.DirectoryPath, "activation_cache")));
        foreach (JsonNode? output in consumer.Request["expected_outputs"]!.AsArray())
        {
            string path = consumer.OutputPath(output!["name"]!.GetValue<string>());
            if (conflict && path == destination)
            {
                Assert.Equal(new byte[] { 0x12, 0x34 }, File.ReadAllBytes(path));
            }
            else
            {
                Assert.False(File.Exists(path));
            }
        }
    }

    /// <summary>
    /// The explicit diagnostic hold remains report-first even after ordinary cache backward is activated.
    /// </summary>
    [Fact]
    public async Task ShouldPublishHeldRouteWhenCacheBackwardSelectsDiagnostics()
    {
        // Given: A real admissible cache consumer with a paired optional diagnostic request.
        using IActivationCacheProcessContext producer = Engine.Create();
        using IActivationCacheProcessContext consumer = Engine.Create();
        producer.DeclareOutput("activation_cache");
        await Engine.RunProducer(producer);
        Engine.ConfigureCached(consumer, producer, producer);
        consumer.WriteArtifact(
            "diagnostic_capture_selection",
            "{\"signal_groups\":[\"output_gradient\"]}"u8.ToArray(),
            ProtocolConstants.ContractId,
            "application/json"
        );
        consumer.DeclareOutput("diagnostic_capture");

        // When: Ordinary dispatch reaches the held optional variant.
        int exit = await Engine.RunConsumer(consumer);

        // Then: Its lawful exit-one report identifies the exact reached route and publishes no numerical artifact.
        Assert.Equal(1, exit);
        NotImplementedRouteAssertions.AssertRefusedWithoutOutputs(
            consumer.ReportPath,
            consumer.Request["expected_outputs"]!.AsArray(),
            consumer.OutputPath,
            $"{Engine.EngineId}.backward-from-cache"
        );
    }
}
