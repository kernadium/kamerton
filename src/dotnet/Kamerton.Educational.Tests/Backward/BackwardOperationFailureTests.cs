using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Threading.Tasks;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.Tests.Forward;
using Kamerton.Educational.Tests.Runner;
using Kamerton.SnapshotArtifacts;
using Kamerton.TensorPack;
using Xunit;

namespace Kamerton.Educational.Tests.Backward;

/// <summary>
/// Ordinary backward refuses incomplete authority and preserves create-once publication through the actual process.
/// </summary>
public sealed class BackwardOperationFailureTests
{
    /// <summary>The ordinary verb has exactly three required source roles and two output roles.</summary>
    [Theory]
    [InlineData("missing-parameters", Label = "missing-parameters")]
    [InlineData("missing-input", Label = "missing-input")]
    [InlineData("missing-target", Label = "missing-target")]
    [InlineData("missing-gradient_snapshot", Label = "missing-gradient-output")]
    [InlineData("missing-backward_output", Label = "missing-backward-output")]
    [InlineData("extra-cache", Label = "extra-cache-input")]
    [InlineData("extra-output", Label = "extra-forward-output")]
    [InlineData("wrong-media", Label = "wrong-input-media-type")]
    [InlineData("null-loss", Label = "missing-loss-identity")]
    [InlineData("capture-without-selection", Label = "unselected-capture-output")]
    public async Task ShouldPublishNoGradientsWhenOrdinaryBackwardRolesAreInvalid(string mutation)
    {
        // Given: One malformed role set over otherwise authenticated ordinary source tensors.
        using ForwardOperationTestContext context = new(loss: LossIdentity.MeanSquaredError);
        BackwardOperationTests.ConfigureRequest(context);
        MutateRoles(context, mutation);
        context.SaveRequest();

        // When: The shipped executable admits ordinary backward rather than retained-cache authority.
        RunnerProcessParityTests.ProcessResult result = await Run(context);

        // Then: Exact usage failure publishes no numeric artifact or snapshot and never changes input bytes.
        RequireFailure(context, result, 2);
    }

    /// <summary>
    /// Shape and finiteness admission precede private numerical execution, while finite overflow is numerical failure.
    /// </summary>
    [Theory]
    [InlineData("input-shape", 2, Label = "wrong-input-shape")]
    [InlineData("target-shape", 2, Label = "wrong-target-shape")]
    [InlineData("input-nonfinite", 3, Label = "nonfinite-input")]
    [InlineData("target-nonfinite", 3, Label = "nonfinite-target")]
    [InlineData("target-overflow", 3, Label = "finite-loss-overflow")]
    [InlineData("bad-crc", 4, Label = "authenticated-bad-input-crc")]
    public async Task ShouldPreserveInputsWhenOrdinaryBackwardTensorAdmissionOrArithmeticFails(
        string mutation,
        int expectedExit
    )
    {
        // Given: Independently authenticated malformed source shape, nonfinite source, finite overflow, or invalid
        // physical CRC.
        using ForwardOperationTestContext context = new(loss: LossIdentity.MeanSquaredError);
        BackwardOperationTests.ConfigureRequest(context);
        string role =
            mutation.StartsWith("input-", StringComparison.Ordinal) || mutation == "bad-crc" ? "input" : "target";
        float value =
            mutation.EndsWith("nonfinite", StringComparison.Ordinal) ? float.NaN
            : mutation == "target-overflow" ? float.MaxValue
            : 0.0F;
        context.WritePack(
            role,
            [
                ForwardOperationTestContext.Floating(
                    role,
                    mutation.EndsWith("shape", StringComparison.Ordinal) ? [1, 4] : [2, 2],
                    [value, value, value, value]
                ),
            ]
        );
        if (mutation == "bad-crc")
        {
            byte[] bytes = File.ReadAllBytes(Path.Combine(context.DirectoryPath, role));
            bytes[^1] ^= 1;
            context.WriteArtifact(
                role,
                bytes,
                ForwardRequestContract.TensorPackContract,
                ForwardRequestContract.TensorPackMediaType
            );
        }

        context.SaveRequest();

        // When: Ordinary backward validates the source records and, only for finite overflow, reaches numerical loss
        // evaluation.
        RunnerProcessParityTests.ProcessResult result = await Run(context);

        // Then: No partially successful output or gradient snapshot is published in any failure class.
        RequireFailure(context, result, expectedExit);
    }

    /// <summary>Cross-entropy targets require exact uint32 class indices below output width.</summary>
    [Theory]
    [InlineData(false, Label = "out-of-range-class")]
    [InlineData(true, Label = "floating-class-target")]
    public async Task ShouldRefuseTargetWhenOrdinaryCrossEntropyClassesAreInvalid(bool wrongDtype)
    {
        // Given: Two classes with either an index equal to output width or floating-point storage.
        using ForwardOperationTestContext context = new(loss: LossIdentity.SoftmaxCrossEntropy);
        BackwardOperationTests.ConfigureRequest(context);
        TensorPackRecord target = wrongDtype
            ? ForwardOperationTestContext.Floating("target", [2], [0.0F, 0.0F])
            : new TensorPackRecord("target", ElementDType.Unsigned32, [2], [2, 0, 0, 0, 0, 0, 0, 0]);
        context.WritePack("target", [target]);
        context.SaveRequest();

        // When: Ordinary backward validates the source target before private forward.
        RunnerProcessParityTests.ProcessResult result = await Run(context);

        // Then: Invalid classes fail admission rather than being converted, clamped or interpreted during indexed loss.
        RequireFailure(context, result, 2);
    }

    /// <summary>A blocked second output cannot leave a partial gradient snapshot or overwrite caller output.</summary>
    [Fact]
    public async Task ShouldPreserveExistingOutputWhenOrdinaryBackwardPublicationCannotCommit()
    {
        // Given: The second required output path already contains caller-owned bytes.
        using ForwardOperationTestContext context = new(loss: LossIdentity.MeanSquaredError);
        BackwardOperationTests.ConfigureRequest(context);
        byte[] original = [0x12, 0x34];
        File.WriteAllBytes(context.OutputPath("backward_output"), original);

        // When: The shared backward transaction stages gradients but cannot commit the whole output set.
        RunnerProcessParityTests.ProcessResult result = await Run(context);

        // Then: Existing bytes survive, no new gradient remains, and all sources remain unchanged.
        RequireFailure(context, result, 4, existingBackwardOutput: true);
        Assert.Equal(original, File.ReadAllBytes(context.OutputPath("backward_output")));
    }

    /// <summary>Held diagnostic wire publication remains an explicit atomic unimplemented outcome.</summary>
    [Fact]
    public async Task ShouldRefuseWhenOrdinaryDiagnosticPublicationIsRequested()
    {
        // Given: A well-formed selection paired with its conditional output role and explicit UNIT-FIXTURE source
        // facts.
        using ForwardOperationTestContext context = new(loss: LossIdentity.MeanSquaredError);
        BackwardOperationTests.ConfigureRequest(context);
        context.WritePack("target", [ForwardOperationTestContext.Floating("target", [2, 2], [0F, 0F, 1F, 1F])]);
        context.WriteArtifact(
            "diagnostic_capture_selection",
            "{\"signal_groups\":[\"per_sample_losses\"]}"u8.ToArray(),
            ProtocolConstants.ContractId,
            "application/json"
        );
        context.DeclareOutput("diagnostic_capture");
        context.SaveRequest();

        // When: The ordinary route receives the paired held diagnostic variant.
        RunnerProcessParityTests.ProcessResult result = await Run(context);

        // Then: No ordinary artifact escapes while the protected diagnostic codec remains held.
        RequireFailure(context, result, 1);
        Assert.False(File.Exists(context.OutputPath("diagnostic_capture")));
    }

    /// <summary>Gradient snapshots always require explicit immutable invocation source context.</summary>
    [Theory]
    [InlineData(null, Label = "missing-context")]
    [InlineData("not-a-commit", Label = "malformed-context")]
    public async Task ShouldFailBeforeNumericalWorkWhenOrdinarySnapshotSourceContextIsUnavailable(string? commit)
    {
        // Given: A valid backward request with absent or malformed child-local snapshot source facts.
        using ForwardOperationTestContext context = new(loss: LossIdentity.MeanSquaredError);
        BackwardOperationTests.ConfigureRequest(context);
        Dictionary<string, string?> environment = BackwardCacheTestContext.FixtureEnvironment;
        environment[SnapshotSourceContext.CommitEnvironmentVariable] = commit;
        if (commit is null)
        {
            // A nullable public commit is lawful; the consumed-input tree is still mandatory.
            environment[SnapshotSourceContext.TreeEnvironmentVariable] = null;
        }

        // When: The child captures its producer context without using runtime Git or substituting HEAD.
        RunnerProcessParityTests.ProcessResult result = await RunnerProcessParityTests.RunBuiltAppHost(
            context.DirectoryPath,
            "backward",
            environment
        );

        // Then: Unavailable binding fails only the snapshot-bearing operation, without numeric artifacts.
        RequireFailure(context, result, 1);
    }

    private static Task<RunnerProcessParityTests.ProcessResult> Run(ForwardOperationTestContext context)
    {
        return RunnerProcessParityTests.RunBuiltAppHost(
            context.DirectoryPath,
            "backward",
            BackwardCacheTestContext.FixtureEnvironment
        );
    }

    private static void RequireFailure(
        ForwardOperationTestContext context,
        RunnerProcessParityTests.ProcessResult result,
        int expectedExit,
        bool existingBackwardOutput = false
    )
    {
        using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(context.ReportPath));
        Assert.True(result.ExitCode == expectedExit, report.RootElement.GetRawText());
        Assert.Equal(expectedExit, report.RootElement.GetProperty("exit_code").GetInt32());
        Assert.Empty(result.StandardOutput);
        Assert.Empty(result.StandardError);
        Assert.Empty(report.RootElement.GetProperty("outputs").EnumerateArray());
        Assert.Empty(report.RootElement.GetProperty("provenance").GetProperty("snapshots").EnumerateArray());
        Assert.False(File.Exists(context.OutputPath("gradient_snapshot")));
        Assert.Equal(existingBackwardOutput, File.Exists(context.OutputPath("backward_output")));
        context.RequireUnchangedInputs();
    }

    private static void MutateRoles(ForwardOperationTestContext context, string mutation)
    {
        if (mutation.StartsWith("missing-", StringComparison.Ordinal))
        {
            string role = mutation["missing-".Length..];
            JsonArray artifacts = context.Request[
                role is "gradient_snapshot" or "backward_output" ? "expected_outputs" : "inputs"
            ]!.AsArray();
            artifacts.Remove(artifacts.Single(artifact => artifact!["name"]!.GetValue<string>() == role));
        }
        else if (mutation == "extra-cache")
        {
            context.WritePack("activation_cache", [ForwardOperationTestContext.Floating("input", [1], [0.0F])]);
        }
        else if (mutation is "extra-output" or "capture-without-selection")
        {
            context.DeclareOutput(mutation == "extra-output" ? "output" : "diagnostic_capture");
        }
        else if (mutation == "wrong-media")
        {
            context.Request["inputs"]![0]!["media_type"] = "application/json";
        }
        else
        {
            Assert.Equal("null-loss", mutation);
            context.Request["configuration"]!["workload_configuration"]!["loss_identity"] = null;
        }
    }
}
