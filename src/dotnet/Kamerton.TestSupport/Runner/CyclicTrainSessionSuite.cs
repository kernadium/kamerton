using System;
using System.Globalization;
using System.IO;
using System.Text;
using System.Text.Json;
using System.Threading.Tasks;
using Kamerton.Contracts.V1;
using Kamerton.SnapshotArtifacts;
using Xunit;

namespace Kamerton.TestSupport.Runner;

/// <summary>Observed exit code, response frame count, stderr and next-state presence for one refusal probe.</summary>
internal sealed record CyclicSessionRefusalOutcome(
    int ExitCode,
    int FrameCount,
    string Stderr,
    bool AnyNextStateOutputPublished
);

/// <summary>Shared cyclic train_sequence_control target fixtures, control bytes and provenance assertions.</summary>
internal static class CyclicTrainSessionAssertions
{
    internal static readonly float[][] Targets =
    [
        [1.0F, 0.0F, 0.0F, 1.0F],
        [0.5F, -0.25F, 0.75F, 1.0F],
        [-0.75F, 0.5F, -0.25F, 0.25F],
    ];

    internal static readonly byte[] CorruptStepInputBytes = Encoding.UTF8.GetBytes("corrupt-tensorpack-bytes");

    internal static byte[] FormatControlBytes(int stepLimit)
    {
        return Encoding.UTF8.GetBytes(
            "{\"schema\":\"kamerton.train-sequence-control/v1\",\"step_count\":"
                + stepLimit.ToString(CultureInfo.InvariantCulture)
                + "}"
        );
    }

    internal static void PopulateUnrolledTargets(int stepCount, Action<int, float[]> setTarget)
    {
        for (int ordinal = 0; ordinal < stepCount; ordinal++)
        {
            setTarget(ordinal, Targets[ordinal % Targets.Length]);
        }
    }

    internal static void PopulateCyclicTargets(Action<int, float[]> setTarget)
    {
        for (int ordinal = 0; ordinal < Targets.Length; ordinal++)
        {
            setTarget(ordinal, Targets[ordinal]);
        }
    }

    internal static void DeleteRequiredStepInput(string directoryPath)
    {
        string stepInputPath = Path.Combine(directoryPath, "step_00000000_input");
        Assert.True(File.Exists(stepInputPath));
        File.Delete(stepInputPath);
        Assert.False(File.Exists(stepInputPath));
    }

    internal static void AssertReportFilesMatchFinalUnrolledStep(
        string expectedReportPath,
        string actualReportPath,
        string expectedAfterCount,
        string expectedOrdinal
    )
    {
        using JsonDocument expectedDocument = JsonDocument.Parse(File.ReadAllBytes(expectedReportPath));
        using JsonDocument actualDocument = JsonDocument.Parse(File.ReadAllBytes(actualReportPath));
        AssertReportMatchesFinalUnrolledStep(
            expectedDocument.RootElement,
            actualDocument.RootElement,
            expectedAfterCount,
            expectedOrdinal
        );
    }

    internal static void AssertReportMatchesFinalUnrolledStep(
        JsonElement expectedReport,
        JsonElement actualReport,
        string expectedAfterCount,
        string expectedOrdinal
    )
    {
        JsonElement actualProvenance = actualReport.GetProperty("provenance");
        JsonElement actualEvidence = actualProvenance.GetProperty("update_evidence");
        string beforeGen = actualEvidence.GetProperty("before").GetProperty("parameter_generation_id").GetString()!;
        string afterGen = actualEvidence.GetProperty("after").GetProperty("parameter_generation_id").GetString()!;
        Assert.Equal("0", actualEvidence.GetProperty("before").GetProperty("update_count").GetString());
        Assert.Equal(expectedAfterCount, actualEvidence.GetProperty("after").GetProperty("update_count").GetString());
        JsonElement actualSteps = actualProvenance.GetProperty("train_steps");
        Assert.Equal(1, actualSteps.GetArrayLength());
        JsonElement expectedSteps = expectedReport.GetProperty("provenance").GetProperty("train_steps");
        JsonElement expectedLast = expectedSteps[expectedSteps.GetArrayLength() - 1];
        JsonElement actualLast = actualSteps[0];
        Assert.Equal(expectedOrdinal, actualLast.GetProperty("step_ordinal").GetString());
        Assert.Equal(expectedLast.GetProperty("loss").GetDouble(), actualLast.GetProperty("loss").GetDouble());
        string actualIncoming = actualLast.GetProperty("incoming_parameter_generation_id").GetString()!;
        string actualOutgoing = actualLast.GetProperty("outgoing_parameter_generation_id").GetString()!;
        Assert.Equal(expectedLast.GetProperty("incoming_parameter_generation_id").GetString(), actualIncoming);
        Assert.Equal(afterGen, actualOutgoing);
        Assert.Equal(expectedAfterCount == "1", actualIncoming == beforeGen);
        Assert.Equal(afterGen, StateProducerReport.UpdatedGeneration(actualReport.Deserialize<EngineReport>()!).Value);
    }
}

/// <summary>
/// Write-once cyclic train pre-READY refusal precedence tests shared across .NET engine apphosts.
/// </summary>
public abstract class CyclicTrainPrecedenceSuite
{
    /// <summary>
    /// Role and distinct-pair admission run before artifact-byte authentication inside live session admission.
    /// </summary>
    [Fact]
    public async Task ShouldRefuseCyclicRoleContradictionBeforeMissingStepArtifactWhenValidating()
    {
        // Given: A cyclic train session request with a duplicate pair and its step_00000000_input deleted on disk.
        // When: The live engine apphost admits the OPEN request.
        CyclicSessionRefusalOutcome outcome = await RunDuplicatePairWithDeletedStepInputAsync(workLimit: 4);

        // Then: Usage-level pair-distinctness refusal (exit 2) wins ahead of missing-file I/O refusal (exit 4).
        Assert.True(outcome.ExitCode == 2, $"Exit {outcome.ExitCode}; stderr: {outcome.Stderr}");
        Assert.True(outcome.FrameCount == 0, $"Unexpected frames={outcome.FrameCount}; stderr: {outcome.Stderr}");
        Assert.Contains("distinct (input, target) artifact pair identities", outcome.Stderr, StringComparison.Ordinal);
        Assert.False(outcome.AnyNextStateOutputPublished);
    }

    /// <summary>
    /// OPEN work-limit verification runs before TensorPack decoding or state resume inside live session preparation.
    /// </summary>
    [Fact]
    public async Task ShouldRefuseOpenLimitMismatchBeforeCorruptTensorPackWhenPreparingSession()
    {
        // Given: A cyclic request with authenticated corrupt step_00000000_input bytes and OPEN=11 != step_count 10.
        // When: The live engine apphost admits OPEN=11 against authenticated step_count=10.
        CyclicSessionRefusalOutcome outcome = await RunOpenLimitMismatchWithCorruptStepInputAsync(
            controlLimit: 10,
            openLimit: 11
        );

        // Then: Usage-level OPEN allowance refusal (exit 2) wins ahead of TensorPack decoding (exit 4).
        Assert.True(outcome.ExitCode == 2, $"Exit {outcome.ExitCode}; stderr: {outcome.Stderr}");
        Assert.True(outcome.FrameCount == 0, $"Unexpected frames={outcome.FrameCount}; stderr: {outcome.Stderr}");
        Assert.Contains("OPEN maximum must equal", outcome.Stderr, StringComparison.Ordinal);
        Assert.False(outcome.AnyNextStateOutputPublished);
    }

    internal abstract Task<CyclicSessionRefusalOutcome> RunDuplicatePairWithDeletedStepInputAsync(int workLimit);

    internal abstract Task<CyclicSessionRefusalOutcome> RunOpenLimitMismatchWithCorruptStepInputAsync(
        int controlLimit,
        int openLimit
    );
}
