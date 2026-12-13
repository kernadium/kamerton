using System;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Threading.Tasks;
using Xunit;

namespace Kamerton.TestSupport.ActivationCache;

/// <summary>Process-level cache consumer lifecycle and role boundaries, written once for each engine.</summary>
public abstract class ActivationCacheRiskSuite
{
    /// <summary>The engine whose cache consumers these tests run; each test project supplies one adapter.</summary>
    internal abstract ActivationCacheEngine Engine { get; }

    /// <summary>Individually valid native payloads do not grant authority for a different original producer.</summary>
    [Theory]
    [InlineData(false, Label = "supplied-other-native-cache")]
    [InlineData(true, Label = "supplied-other-valid-parameters")]
    public async Task ShouldRefuseBackwardWhenSuppliedArtifactBelongsToAnotherProducer(bool parameters)
    {
        // Given: Two successful native producers with different legal parameter bytes and cache inventories.
        using IActivationCacheProcessContext producer = Engine.Create();
        using IActivationCacheProcessContext other = Engine.CreateWithOtherParameters();
        using IActivationCacheProcessContext consumer = Engine.Create();

        producer.DeclareOutput("activation_cache");
        other.DeclareOutput("activation_cache");
        await Engine.RunProducer(producer);
        await Engine.RunProducer(other);
        Engine.ConfigureCached(consumer, producer, producer);
        string role = parameters ? "parameters" : "activation_cache";
        byte[] changed = File.ReadAllBytes(
            parameters ? Path.Combine(other.DirectoryPath, role) : other.OutputPath(role)
        );
        consumer.WriteArtifact(role, changed, Engine.TensorPackContract, Engine.TensorPackMediaType);

        // When: The consumer authenticates these bytes but joins them against the original producer report.
        int exit = await Engine.RunConsumer(consumer);

        // Then: The well-formed mismatch is refused before native backward and nothing is published.
        Assert.Equal(2, exit);
        using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(consumer.ReportPath));
        RequireNoOutputs(consumer, report);
        Assert.Equal(changed, File.ReadAllBytes(Path.Combine(consumer.DirectoryPath, role)));
    }

    /// <summary>Admission-only and post-start numerical failures have distinct cache lifetime dispositions.</summary>
    [Theory]
    [InlineData(false, Label = "nonfinite-target-before-numerical-backward")]
    [InlineData(true, Label = "finite-target-loss-overflow-after-start")]
    public async Task ShouldRetainImmutableCacheWhenBackwardNumericsRefuse(bool overflow)
    {
        // Given: One real persisted cache and a target that fails either admission or numerical loss arithmetic.
        using IActivationCacheProcessContext producer = Engine.Create();
        using IActivationCacheProcessContext consumer = Engine.Create();
        using IActivationCacheProcessContext retry = Engine.Create();
        producer.DeclareOutput("activation_cache");
        await Engine.RunProducer(producer);
        Engine.ConfigureCached(consumer, producer, producer);
        Engine.WriteTarget(consumer, [overflow ? float.MaxValue : float.NaN, 0F, 0F, 0F]);
        byte[] cache = File.ReadAllBytes(Path.Combine(consumer.DirectoryPath, "activation_cache"));

        // When: The actual ordinary consumer encounters the nonfinite condition.
        int exit = await Engine.RunConsumer(consumer);

        // Then: Nothing publishes, the report states the exact local lifetime boundary, and fresh invocation authority
        // can retry immutable bytes.
        Assert.Equal(3, exit);
        using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(consumer.ReportPath));
        Assert.Equal("non_finite", report.RootElement.GetProperty("error").GetProperty("reason_code").GetString());
        string message = report.RootElement.GetProperty("error").GetProperty("message").GetString()!;
        Assert.Contains(
            overflow ? "cache authority was consumed" : "cache authority is unchanged",
            message,
            StringComparison.Ordinal
        );
        if (overflow)
        {
            Assert.Contains("Execute forward again", message, StringComparison.Ordinal);
        }
        RequireNoOutputs(consumer, report);
        Assert.Equal(cache, File.ReadAllBytes(Path.Combine(consumer.DirectoryPath, "activation_cache")));
        Engine.ConfigureCached(retry, producer, producer);
        await Engine.RunProducer(retry);
    }

    /// <summary>
    /// Until the loss-selection composition contract changes, a prediction-only cache cannot become loss-configured
    /// backward authority.
    /// </summary>
    [Fact]
    public async Task ShouldRefuseLossConfiguredBackwardWhenProducerWasPredictionOnly()
    {
        // Given: A real target-free prediction cache with a null loss identity.
        using IActivationCacheProcessContext producer = Engine.Create();
        using IActivationCacheProcessContext consumer = Engine.Create();
        producer.Request["configuration"]!["workload_configuration"]!["loss_identity"] = null;
        JsonArray inputs = producer.Request["inputs"]!.AsArray();
        inputs.Remove(inputs.Single(input => input!["name"]!.GetValue<string>() == "target"));
        JsonArray outputs = producer.Request["expected_outputs"]!.AsArray();
        outputs.Remove(outputs.Single(output => output!["name"]!.GetValue<string>() == "loss"));
        producer.DeclareOutput("activation_cache");
        await Engine.RunProducer(producer);
        Engine.ConfigureCached(consumer, producer, producer);

        // When: The consumer supplies a target and nonnull loss identity under a distinct complete configuration.
        int exit = await Engine.RunConsumer(consumer);

        // Then: No silently broadened cache matching or private forward replay occurs.
        Assert.Equal(2, exit);
        using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(consumer.ReportPath));
        RequireNoOutputs(consumer, report);
    }

    /// <summary>
    /// Dump has an exact byte-only role contract and cannot execute a workload or relabel its artifact format.
    /// </summary>
    [Theory]
    [InlineData("workload", Label = "dump-no-batch-workload")]
    [InlineData("role", Label = "dump-exact-cache-input-role")]
    [InlineData("contract", Label = "dump-exact-cache-contract")]
    public async Task ShouldRefuseDumpWhenItsDeclaredEnvelopeIsIncompatible(string mutation)
    {
        // Given: One valid original producer and a dump request with one incompatible role/configuration field.
        using IActivationCacheProcessContext producer = Engine.Create();
        using IActivationCacheProcessContext consumer = Engine.Create();
        producer.DeclareOutput("activation_cache");
        await Engine.RunProducer(producer);
        Engine.ConfigureDump(consumer, producer);
        if (mutation == "workload")
        {
            consumer.Request["configuration"]!["workload_configuration"] = producer.Request["configuration"]![
                "workload_configuration"
            ]!.DeepClone();
        }
        else
        {
            JsonNode input = consumer.Request["inputs"]!
                .AsArray()
                .Single(value => value!["name"]!.GetValue<string>() == "activation_cache")!;
            input[mutation == "role" ? "name" : "contract_id"] =
                mutation == "role" ? "other_cache" : "kamerton:other:1.0";
        }

        // When: The real byte-only route validates its operation envelope.
        int exit = await Engine.RunConsumer(consumer);

        // Then: A well-formed incompatible envelope refuses with no republished bytes.
        Assert.Equal(2, exit);
        using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(consumer.ReportPath));
        RequireNoOutputs(consumer, report);
    }

    private static void RequireNoOutputs(IActivationCacheProcessContext context, JsonDocument report)
    {
        Assert.Empty(report.RootElement.GetProperty("outputs").EnumerateArray());
        Assert.All(context.Request["expected_outputs"]!.AsArray(), output =>
            Assert.False(File.Exists(context.OutputPath(output!["name"]!.GetValue<string>())))
        );
    }
}
