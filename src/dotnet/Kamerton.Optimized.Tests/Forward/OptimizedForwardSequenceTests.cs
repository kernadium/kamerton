using System;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Numerics;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Threading.Tasks;
using Kamerton.Contracts.V1;
using Kamerton.Optimized.Engine.Parameter;
using Kamerton.Optimized.Runner;
using Kamerton.RunnerSupport;
using Xunit;

namespace Kamerton.Optimized.Tests.Forward;

/// <summary>Ordinary process sequences bind every input ordinal and publish only the actual final prediction.</summary>
public sealed class OptimizedForwardSequenceTests
{
    /// <summary>Declared K-input bytes participate in preflight before primary parameters are read.</summary>
    [Theory]
    [InlineData(false, Label = "authentic-inputs")]
    [InlineData(true, Label = "same-extent-corrupt-payload")]
    public void ShouldReportCapacityFailureWhenDeclaredInputBytesExceedTheInjectedLimit(bool corruptPayload)
    {
        // Given: Real small distinct input artifacts, with no model payload decoded yet.
        using OptimizedForwardProcessContext context = new(loss: null);
        SetSequence(context, 7);
        JsonArray inputs = context.Request["inputs"]!.AsArray();
        ulong known = inputs
            .Where(input => input!["name"]!.GetValue<string>() != ForwardSequenceContract.ControlRole)
            .Aggregate(0UL, (sum, input) =>
                checked(sum + ulong.Parse(input!["byte_count"]!.GetValue<string>(), CultureInfo.InvariantCulture))
            );
        if (corruptPayload)
        {
            string parameterPath = Path.Combine(context.DirectoryPath, "parameters");
            byte[] bytes = File.ReadAllBytes(parameterPath);
            bytes[^1] ^= 1;
            File.WriteAllBytes(parameterPath, bytes);
        }
        string requestPath = Path.Combine(context.DirectoryPath, "request.json");
        File.WriteAllBytes(
            requestPath,
            ProtocolJson.Canonicalize(JsonSerializer.SerializeToUtf8Bytes(context.Request))
        );
        // When: Predispatch reaches the same checked transport bound used by ordinary execution.
        int code = RunnerApplication.Run(["forward", "--request", requestPath, "--report", context.ReportPath], () =>
            new MaterializationLimit(known - 1, "TEST_ONLY:declared")
        );
        // Then: The genuine capacity refusal precedes graph/parameter payload construction.
        Assert.Equal(1, code);
        OptimizedForwardVariantTests.RequireReport(context, "failed", 1, "allocation_failed", null);
        Assert.Contains("TEST_ONLY:declared", File.ReadAllText(context.ReportPath), StringComparison.Ordinal);
        OptimizedForwardFailureTests.RequireNoOutputs(context);
    }

    /// <summary>Malformed declarations cannot crash or be relabeled as capacity failures.</summary>
    [Theory]
    [InlineData("abc", 2, Label = "nonnumeric-count")]
    [InlineData("-1", 2, Label = "negative-count")]
    [InlineData("18446744073709551616", 2, Label = "uint64-overflow")]
    [InlineData("two-maximal", 2, Label = "sum-overflow")]
    [InlineData("extent", 4, Label = "wrong-extent")]
    [InlineData("content", 4, Label = "wrong-content")]
    public void ShouldPublishDeclarationFailureWhenForwardCapacityLimitIsAlsoSmall(string fault, int expectedCode)
    {
        // Given: One valid sequence and a planted malformed or inconsistent extent.
        using OptimizedForwardProcessContext context = new(loss: null);
        SetSequence(context, 7);
        JsonArray inputs = context.Request["inputs"]!.AsArray();
        JsonNode parameters = inputs.Single(input => input!["name"]!.GetValue<string>() == "parameters")!;
        if (fault == "content")
        {
            parameters["sha256"] = new string('f', 64);
        }
        else
        {
            parameters["byte_count"] = fault switch
            {
                "two-maximal" => "18446744073709551615",
                "extent" => "1",
                _ => fault,
            };
        }
        if (fault == "two-maximal")
        {
            inputs.Last()!["byte_count"] = "18446744073709551615";
        }
        string requestPath = Path.Combine(context.DirectoryPath, "request.json");
        File.WriteAllBytes(
            requestPath,
            ProtocolJson.Canonicalize(JsonSerializer.SerializeToUtf8Bytes(context.Request))
        );
        // When: The real predispatch path sees a valid destination and finite injected limit.
        int code = RunnerApplication.Run(["forward", "--request", requestPath, "--report", context.ReportPath], () =>
            fault == "content" ? null : new MaterializationLimit(1, "TEST_ONLY:declaration-precedence")
        );
        // Then: The declared-artifact error wins with a report, never an uncaught parser/sum exception.
        Assert.Equal(expectedCode, code);
        using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(context.ReportPath));
        Assert.Equal(expectedCode, report.RootElement.GetProperty("exit_code").GetInt32());
        Assert.NotEqual(
            "allocation_failed",
            report.RootElement.GetProperty("error").GetProperty("reason_code").GetString()
        );
        OptimizedForwardFailureTests.RequireNoOutputs(context);
    }

    /// <summary>A pinned report destination permits truthful I/O failure even when input access is denied.</summary>
    [Fact]
    public void ShouldPublishIoReportWhenPredispatchDependencyDeniesAccess()
    {
        // Given: A bounded valid request with an explicit denied-access fault at its predispatch dependency.
        using OptimizedForwardProcessContext context = new(loss: null);
        SetSequence(context, 7);
        string requestPath = Path.Combine(context.DirectoryPath, "request.json");
        File.WriteAllBytes(
            requestPath,
            ProtocolJson.Canonicalize(JsonSerializer.SerializeToUtf8Bytes(context.Request))
        );
        // When: The same ordinary report owner catches the actual access-error type.
        int code = RunnerApplication.Run(["forward", "--request", requestPath, "--report", context.ReportPath], () =>
            throw new UnauthorizedAccessException("TEST_ONLY:denied input access")
        );
        // Then: The typed cause is retained with request joins, exit4 and no numerical output.
        Assert.Equal(4, code);
        OptimizedForwardVariantTests.RequireReport(context, "io_or_format_error", 4, "invalid_artifact", null);
        Assert.Contains(
            "TEST_ONLY:denied input access",
            File.ReadAllText(context.ReportPath),
            StringComparison.Ordinal
        );
        OptimizedForwardFailureTests.RequireNoOutputs(context);
    }

    /// <summary>Zero-extent special files are refused before their potentially blocking open.</summary>
    [Theory]
    [InlineData(false, Label = "device")]
    [InlineData(true, Label = "fifo")]
    public async Task ShouldPublishIoReportWithoutBlockingWhenInputIsASpecialFile(bool fifo)
    {
        // Given: An actual device or FIFO and a positive declared parameter count.
        using OptimizedForwardProcessContext context = new(loss: null);
        SetSequence(context, 7);
        string path = "/dev/null";
        if (fifo)
        {
            path = Path.Combine(context.DirectoryPath, "fifo");
            OptimizedForwardProcessContext.CreateFifo(path);
        }
        context.Request["inputs"]!.AsArray().Single(input => input!["name"]!.GetValue<string>() == "parameters")![
            "path"
        ] = path;
        // When: The bounded ordinary child reaches metadata-only preflight.
        int code = await context.Run();
        // Then: Both special files produce an authenticated I/O report, not a hang or crash.
        Assert.Equal(4, code);
        OptimizedForwardVariantTests.RequireReport(context, "io_or_format_error", 4, "invalid_artifact", null);
        Assert.Contains(
            "Input parameters has the wrong byte count.",
            File.ReadAllText(context.ReportPath),
            StringComparison.Ordinal
        );
        OptimizedForwardFailureTests.RequireNoOutputs(context);
    }

    private static readonly float[][] Cycle =
    [
        [0.25F, -0.5F, 0.75F, 0.125F],
        [-0.25F, 0.5F, 0.125F, 0.75F],
        [0.5F, 0.25F, -0.75F, 0.125F],
        [-0.5F, -0.25F, 0.75F, 0.125F],
    ];

    /// <summary>The final ordinal may lie inside a later cycle for either supported storage type.</summary>
    [Theory]
    [InlineData(false, 7, Label = "fp32-seven-forwards")]
    [InlineData(true, 10, Label = "bf16-ten-forwards")]
    public async Task ShouldKeepOnlyFinalPredictionWhenSequenceEndsInsideRepeatedInputCycle(bool bfloat16, int count)
    {
        // Given: Four distinct canonical inputs referenced cyclically by a non-divisible prefix.
        using OptimizedForwardProcessContext context = new(bfloat16, loss: null);
        SetSequence(context, count);
        float[] finalInput = Cycle[(count - 1) % Cycle.Length];
        byte[] expected = bfloat16
            ? context.ExpectedOutput<BFloat16>(out _, finalInput)
            : context.ExpectedOutput<float>(out _, finalInput);

        // When: The real ordinary executable runs the resident forward request.
        int exit = await context.Run();

        // Then: Only the actual last output is published, without loss or backward cache.
        Assert.Equal(0, exit);
        Assert.Equal(expected, File.ReadAllBytes(context.OutputPath("output")));
        Assert.False(File.Exists(context.OutputPath("loss")));
        Assert.False(File.Exists(context.OutputPath("activation_cache")));
        JsonObject report = JsonNode.Parse(File.ReadAllBytes(context.ReportPath))!.AsObject();
        Assert.Empty(report["provenance"]!["train_steps"]!.AsArray());
        Assert.Empty(report["provenance"]!["snapshots"]!.AsArray());
    }

    /// <summary>Exact role admission happens before graph execution, not after accepting an incomplete cycle.</summary>
    [Theory]
    [InlineData("gap", Label = "missing-middle-ordinal")]
    [InlineData("target", Label = "target-in-forward-sequence")]
    [InlineData("mixed", Label = "single-and-ordered-input-mixed")]
    public async Task ShouldRejectSequenceWhenInputOrdinalIsMissingOrMalformed(string mutation)
    {
        // Given: One otherwise authentic sequence with a planted role mismatch.
        using OptimizedForwardProcessContext context = new(loss: null);
        SetSequence(context, 3);
        JsonNode last = context.Request["inputs"]!.AsArray().Last()!;
        last["name"] = mutation switch
        {
            "gap" => "step_00000003_input",
            "target" => "step_00000002_target",
            _ => "input",
        };

        // When: The actual process admits this closed ordinary request.
        int exit = await context.Run();

        // Then: It returns typed usage refusal without silently skipping an input or publishing output.
        Assert.Equal(2, exit);
        OptimizedForwardVariantTests.RequireReport(
            context,
            "usage_or_configuration_error",
            2,
            "invalid_request_or_configuration",
            null
        );
        OptimizedForwardFailureTests.RequireNoOutputs(context);
    }

    /// <summary>The control must be admitted before authenticating or reading any weights.</summary>
    [Theory]
    [InlineData("missing", Label = "missing-control")]
    [InlineData("duplicate", Label = "duplicate-control")]
    [InlineData("expanded", Label = "N-files-with-duplicate-identities")]
    [InlineData("noncanonical", Label = "authenticated-noncanonical-json")]
    [InlineData("{\"forward_count\":true}", Label = "boolean-count")]
    [InlineData("{\"forward_count\":3}", Label = "K-greater-than-N")]
    [InlineData("{\"forward_count\":4097}", Label = "N-over-4096")]
    [InlineData("{\"forward_count\":7,\"extra\":1}", Label = "unknown-field")]
    public async Task ShouldRefuseBeforeWeightAuthenticationWhenSequenceControlIsInvalid(string mutation)
    {
        // Given: Real canonical K-input fixtures; the parameter file is intentionally absent.
        using OptimizedForwardProcessContext context = new(loss: null);
        SetSequence(context, 7);
        JsonArray inputs = context.Request["inputs"]!.AsArray();
        JsonNode control = inputs.Single(input =>
            input!["name"]!.GetValue<string>() == ForwardSequenceContract.ControlRole
        )!;
        File.Delete(Path.Combine(context.DirectoryPath, "parameters"));
        if (mutation == "missing")
        {
            inputs.Remove(control);
        }
        else if (mutation == "duplicate")
        {
            inputs.Add(control.DeepClone());
        }
        else if (mutation == "expanded")
        {
            JsonNode extra = inputs
                .First(input => input!["name"]!.GetValue<string>() == "step_00000000_input")!
                .DeepClone();
            extra["name"] = "step_00000004_input";
            inputs.Add(extra);
        }
        else
        {
            JsonObject value = JsonNode
                .Parse(mutation == "noncanonical" ? "{\"forward_count\":7}" : mutation)!
                .AsObject();
            value["schema"] = ForwardSequenceContract.ControlSchema;
            byte[] payload = ProtocolJson.Canonicalize(JsonSerializer.SerializeToUtf8Bytes(value));
            if (mutation == "noncanonical")
            {
                payload = [(byte)' ', .. payload];
            }
            context.WriteArtifact(
                ForwardSequenceContract.ControlRole,
                payload,
                ProtocolConstants.ContractId,
                "application/json"
            );
        }
        // When: Real process predispatch admits the sequence before its general artifact authentication.
        int exit = await context.Run();
        // Then: The specific usage refusal wins, not the missing-weight I/O failure.
        Assert.Equal(2, exit);
        OptimizedForwardVariantTests.RequireReport(
            context,
            "usage_or_configuration_error",
            2,
            "invalid_request_or_configuration",
            null
        );
        OptimizedForwardFailureTests.RequireNoOutputs(context);
    }

    private static void SetSequence(OptimizedForwardProcessContext context, int count)
    {
        JsonArray inputs = context.Request["inputs"]!.AsArray();
        JsonNode parameters = inputs.Single(input => input!["name"]!.GetValue<string>() == "parameters")!.DeepClone();
        JsonNode[] cycle = new JsonNode[Cycle.Length];
        for (int index = 0; index < Cycle.Length; index++)
        {
            string name = "cycle_" + index.ToString(CultureInfo.InvariantCulture);
            context.WritePack(name, [OptimizedForwardProcessContext.Floating("input", [2, 2], Cycle[index])]);
            cycle[index] = inputs.Single(input => input!["name"]!.GetValue<string>() == name)!.DeepClone();
        }

        inputs.Clear();
        inputs.Add(parameters);
        context.WriteArtifact(
            ForwardSequenceContract.ControlRole,
            ProtocolJson.Canonicalize(
                JsonSerializer.SerializeToUtf8Bytes(
                    new { schema = ForwardSequenceContract.ControlSchema, forward_count = count }
                )
            ),
            ProtocolConstants.ContractId,
            "application/json"
        );
        for (int index = 0; index < System.Math.Min(count, Cycle.Length); index++)
        {
            JsonNode source = cycle[index].DeepClone();
            source["name"] = "step_" + index.ToString("D8", CultureInfo.InvariantCulture) + "_input";
            inputs.Add(source);
        }
    }
}
