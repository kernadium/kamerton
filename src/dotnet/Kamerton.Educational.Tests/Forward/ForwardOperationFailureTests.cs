using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.IO;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Threading.Tasks;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.Runner.Operation;
using Kamerton.Educational.Tests.Backward;
using Kamerton.Educational.Tests.Runner;
using Kamerton.SnapshotArtifacts;
using Kamerton.TensorPack;
using Xunit;

namespace Kamerton.Educational.Tests.Forward;

/// <summary>
/// Ordinary forward refuses unauthenticated, mismatched or unavailable work without partial publication.
/// </summary>
public sealed class ForwardOperationFailureTests
{
    /// <summary>Caller-owned contract failures remain distinct from byte failures and numerical refusal.</summary>
    [Theory]
    [InlineData("missing-input", 2, Label = "missing-required-input")]
    [InlineData("input-contract", 2, Label = "wrong-input-contract")]
    [InlineData("missing-output", 2, Label = "missing-required-output")]
    [InlineData("extra-output", 2, Label = "unknown-output")]
    [InlineData("missing-target", 2, Label = "loss-without-target")]
    [InlineData("missing-loss", 2, Label = "target-without-loss")]
    [InlineData("null-workload", 2, Label = "missing-workload")]
    [InlineData("execution", 2, Label = "configuration-execution-mismatch")]
    [InlineData("substitution", 2, Label = "substitution-forbidden")]
    [InlineData("shape", 2, Label = "source-shape-mismatch")]
    [InlineData("record-name", 2, Label = "source-name-mismatch")]
    [InlineData("nonfinite-input", 3, Label = "nonfinite-input")]
    [InlineData("nonfinite-target", 3, Label = "nonfinite-target")]
    [InlineData("loss-overflow", 3, Label = "nonfinite-derived-loss")]
    [InlineData("digest", 4, Label = "unauthenticated-input")]
    [InlineData("extent", 4, Label = "trailing-input-byte")]
    public async Task ShouldPublishNoNumericalOutputsWhenForwardAdmissionFails(string mutation, int expectedExit)
    {
        // Given: One broken request/artifact join in an otherwise complete loss-bearing forward request.
        using ForwardOperationTestContext context = new(loss: LossIdentity.MeanSquaredError);
        Mutate(context, mutation);

        // When: The shipped executable admits the ordinary request and authenticates its declared source bytes.
        RunnerProcessParityTests.ProcessResult result = await RunnerProcessParityTests.RunBuiltAppHost(
            context.DirectoryPath,
            "forward"
        );

        // Then: The exact failure class escapes, but neither a numerical output nor a cache is published.
        RequireFailure(context, result, expectedExit);
    }

    /// <summary>Class indices are discrete uint32 sources, checked before any indexed loss access.</summary>
    [Theory]
    [InlineData(false, Label = "floating-class-target")]
    [InlineData(true, Label = "out-of-range-class-index")]
    public async Task ShouldRejectClassTargetWhenDtypeOrIndexIsInvalid(bool invalidIndex)
    {
        // Given: Cross-entropy with either an FP32 target or a uint32 index equal to output_width.
        using ForwardOperationTestContext context = new(loss: LossIdentity.SoftmaxCrossEntropy);
        byte[] payload = new byte[2 * sizeof(uint)];
        BinaryPrimitives.WriteUInt32LittleEndian(payload, 2);
        context.WritePack(
            "target",
            [
                invalidIndex
                    ? new TensorPackRecord("target", ElementDType.Unsigned32, [2], payload)
                    : ForwardOperationTestContext.Floating("target", [2], [0.0F, 0.0F]),
            ]
        );
        context.SaveRequest();

        // When: The real process validates the supplied loss target.
        RunnerProcessParityTests.ProcessResult result = await RunnerProcessParityTests.RunBuiltAppHost(
            context.DirectoryPath,
            "forward"
        );

        // Then: This well-formed but incompatible target is a usage error, never an inferred replacement tensor.
        RequireFailure(context, result, 2);
    }

    /// <summary>
    /// Fixture-only process tests prove explicit source propagation, never real binary/source linkage or conformance.
    /// </summary>
    [Theory]
    [InlineData(false, Label = "unit-fixture-prediction-and-cache")]
    [InlineData(true, Label = "unit-fixture-loss-and-cache")]
    public async Task ShouldRetainProducerIdentityWhenCacheSourceContextIsSupplied(bool loss)
    {
        // Given: A lawful forward declaration and syntactically valid UNIT-FIXTURE source facts, not actual build
        // identities.
        using ForwardOperationTestContext context = new(loss: loss ? LossIdentity.MeanSquaredError : null);
        context.DeclareOutput("activation_cache");
        context.SaveRequest();

        string fixtureCommit = new('1', 40);
        string fixtureTree = new('2', 40);
        Dictionary<string, string?> environment = new()
        {
            [SnapshotSourceContext.CommitEnvironmentVariable] = fixtureCommit,
            [SnapshotSourceContext.TreeEnvironmentVariable] = fixtureTree,
        };

        // When: This child alone receives the fixture context; parent environment cannot choose the expected outcome.
        RunnerProcessParityTests.ProcessResult result = await RunnerProcessParityTests.RunBuiltAppHost(
            context.DirectoryPath,
            "forward",
            environment
        );

        // Then: Cache publication carries the supplied fixture identity without claiming build-linkage certification.
        BackwardCacheTestContext.RequireSuccess(context, result);
        using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(context.ReportPath));
        JsonElement source = report
            .RootElement.GetProperty("provenance")
            .GetProperty("snapshots")[0]
            .GetProperty("producer_identity")
            .GetProperty("source");
        Assert.Equal(fixtureCommit, source.GetProperty("commit").GetString());
        Assert.Equal(fixtureTree, source.GetProperty("tree").GetString());
        Assert.True(File.Exists(context.OutputPath("activation_cache")));
        Assert.False(OperationRouteRegistry.IsUnimplementedVerb("forward"));
        Assert.True(OperationRouteRegistry.IsRegisteredForVerb("forward", "dotnet_educational.forward"));
    }

    /// <summary>Cache export requires producer source facts; cacheless prediction needs no snapshot context.</summary>
    [Theory]
    [InlineData(false, true, Label = "missing-context-cache")]
    [InlineData(true, true, Label = "malformed-context-cache")]
    [InlineData(true, false, Label = "malformed-context-cacheless")]
    public async Task ShouldRefuseCacheExportWhenSourceContextIsMissingOrMalformed(bool malformed, bool cache)
    {
        // Given: An otherwise lawful request and a child-local absent or malformed orchestration context.
        using ForwardOperationTestContext context = new(loss: LossIdentity.MeanSquaredError);
        if (cache)
        {
            context.DeclareOutput("activation_cache");
            context.SaveRequest();
        }

        Dictionary<string, string?> environment = new()
        {
            [SnapshotSourceContext.CommitEnvironmentVariable] = malformed ? "not-a-git-identity" : null,
            [SnapshotSourceContext.TreeEnvironmentVariable] = null,
        };

        // When: Only this child process receives those source facts; no fake committed identity is asserted.
        RunnerProcessParityTests.ProcessResult result = await RunnerProcessParityTests.RunBuiltAppHost(
            context.DirectoryPath,
            "forward",
            environment
        );

        // Then: Snapshot work refuses before publication, while ordinary numeric output/loss remains available.
        if (cache)
        {
            RequireFailure(context, result, 1);
            using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(context.ReportPath));
            Assert.Equal(
                "forward_failed_after_admission",
                report.RootElement.GetProperty("error").GetProperty("reason_code").GetString()
            );
        }
        else
        {
            Assert.Equal(0, result.ExitCode);
            Assert.Equal(0.15625F, ForwardOperationTestContext.Values(context.ReadOutput("loss"))[0]);
        }
    }

    /// <summary>Publication commits all declared outputs create-once, with the report last.</summary>
    [Fact]
    public async Task ShouldPreserveExistingArtifactWhenLossDestinationAlreadyExists()
    {
        // Given: The second declared output has preexisting bytes that belong to the caller.
        using ForwardOperationTestContext context = new(loss: LossIdentity.MeanSquaredError);
        byte[] existing = [0x12, 0x34];
        File.WriteAllBytes(context.OutputPath("loss"), existing);

        // When: The executable attempts to publish the private prediction and scalar loss together.
        RunnerProcessParityTests.ProcessResult result = await RunnerProcessParityTests.RunBuiltAppHost(
            context.DirectoryPath,
            "forward"
        );

        // Then: The earlier output is rolled back and the conflicting artifact remains unchanged.
        Assert.Equal(4, result.ExitCode);
        Assert.Empty(result.StandardOutput);
        Assert.Empty(result.StandardError);
        Assert.False(File.Exists(context.OutputPath("output")));
        Assert.Equal(existing, File.ReadAllBytes(context.OutputPath("loss")));
        context.RequireUnchangedInputs();
    }

    private static void Mutate(ForwardOperationTestContext context, string mutation)
    {
        JsonObject request = context.Request;
        JsonArray inputs = request["inputs"]!.AsArray();
        JsonArray outputs = request["expected_outputs"]!.AsArray();
        switch (mutation)
        {
            case "missing-input":
                inputs.RemoveAt(1);
                break;
            case "input-contract":
                inputs[1]!["contract_id"] = "kamerton:configuration:1.0";
                break;
            case "missing-output":
                outputs.RemoveAt(0);
                break;
            case "extra-output":
                context.DeclareOutput("gradients");
                break;
            case "missing-target":
                inputs.RemoveAt(2);
                break;
            case "missing-loss":
                outputs.RemoveAt(1);
                break;
            case "null-workload":
                request["configuration"]!["workload_configuration"] = null;
                break;
            case "execution":
                request["configuration"]!["execution_configuration"]!["device_id"] = "different_cpu";
                break;
            case "substitution":
                request["allow_substitution"] = true;
                break;
            default:
                MutateArtifact(context, mutation);
                break;
        }

        context.SaveRequest();
    }

    private static void MutateArtifact(ForwardOperationTestContext context, string mutation)
    {
        switch (mutation)
        {
            case "shape":
                context.WritePack(
                    "input",
                    [ForwardOperationTestContext.Floating("input", [1, 4], [0.0F, 0.0F, 0.0F, 0.0F])]
                );
                break;
            case "record-name":
                context.WritePack(
                    "input",
                    [ForwardOperationTestContext.Floating("wrong", [2, 2], [0.0F, 0.0F, 0.0F, 0.0F])]
                );
                break;
            case "nonfinite-input":
                context.WritePack(
                    "input",
                    [ForwardOperationTestContext.Floating("input", [2, 2], [float.NaN, 0.0F, 0.0F, 0.0F])]
                );
                break;
            case "nonfinite-target":
                context.WritePack(
                    "target",
                    [ForwardOperationTestContext.Floating("target", [2, 2], [float.PositiveInfinity, 0.0F, 0.0F, 0.0F])]
                );
                break;
            case "loss-overflow":
                context.WritePack(
                    "target",
                    [
                        ForwardOperationTestContext.Floating(
                            "target",
                            [2, 2],
                            [float.MaxValue, float.MaxValue, float.MaxValue, float.MaxValue]
                        ),
                    ]
                );
                break;
            case "digest":
                context.Request["inputs"]![1]!["sha256"] = new string('0', 64);
                break;
            case "extent":
                File.AppendAllText(Path.Combine(context.DirectoryPath, "input"), " ");
                break;
            default:
                throw new ArgumentOutOfRangeException(nameof(mutation));
        }
    }

    private static void RequireFailure(
        ForwardOperationTestContext context,
        RunnerProcessParityTests.ProcessResult result,
        int expectedExit
    )
    {
        Assert.Equal(expectedExit, result.ExitCode);
        Assert.Empty(result.StandardOutput);
        Assert.Empty(result.StandardError);
        Assert.False(File.Exists(context.OutputPath("output")));
        Assert.False(File.Exists(context.OutputPath("loss")));
        Assert.False(File.Exists(context.OutputPath("activation_cache")));
        Assert.Empty(Directory.GetFiles(Path.Combine(context.DirectoryPath, "outputs"), "*.tmp"));
        if (File.Exists(context.ReportPath))
        {
            using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(context.ReportPath));
            Assert.Equal(expectedExit, report.RootElement.GetProperty("exit_code").GetInt32());
            Assert.Equal(0, report.RootElement.GetProperty("outputs").GetArrayLength());
        }
    }
}
