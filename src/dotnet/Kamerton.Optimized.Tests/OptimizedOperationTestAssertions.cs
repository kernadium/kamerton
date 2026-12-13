using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Security.Cryptography;
using System.Text.Json;
using System.Threading.Tasks;
using Kamerton.Optimized.Runner.Executions;
using Kamerton.Optimized.Tests.Forward;
using Kamerton.Optimized.Tests.TrainStep;
using Kamerton.SnapshotArtifacts;
using Kamerton.TestSupport.Execution;
using Xunit;

namespace Kamerton.Optimized.Tests;

/// <summary>Captured process exit code and pre-run input snapshot for native operation assertions.</summary>
internal readonly record struct NativeProcessRunResult(int ExitCode, Dictionary<string, byte[]> BeforeInputs);

/// <summary>Shared process-output, checkpoint, and snapshot assertions for dotnet_optimized operation tests.</summary>
internal static class OptimizedOperationTestAssertions
{
    internal static void RequireCheckpointOutputs(
        Func<string, string> outputPath,
        OptimizedExecutionCheckpoint expected
    )
    {
        (string Role, Func<Stream> Read)[] members =
        [
            ("next_parameters", expected.OpenParameters),
            ("next_optimizer_state", expected.OpenOptimizerDescriptor),
            ("next_optimizer_state_tensorpack", expected.OpenOptimizerState),
            ("next_neuron_reset_ledger", expected.OpenGenerationLedger),
        ];
        foreach ((string role, Func<Stream> read) in members)
        {
            Assert.Equal(PersistedExecutionInputs.ReadMember(read), File.ReadAllBytes(outputPath(role)));
        }
    }

    internal static async Task<NativeProcessRunResult> RunProcessAsync(
        OptimizedForwardProcessContext process,
        Func<Task<int>> run
    )
    {
        Dictionary<string, byte[]> before = process.InputBytes();
        return new NativeProcessRunResult(await run(), before);
    }

    internal static void RequireNativeProcessRun(NativeProcessRunResult run, Action requireNative)
    {
        Assert.Equal(0, run.ExitCode);
        requireNative();
        OptimizedForwardOperationTests.RequireInputsUnchanged(run.BeforeInputs);
    }

    internal static void RequireSnapshotProducerAndInputs(JsonElement snapshot, string inputSha256, string targetSha256)
    {
        Assert.Equal(
            "dotnet_optimized",
            snapshot.GetProperty("producer_identity").GetProperty("implementation").GetProperty("family_id").GetString()
        );
        Assert.Equal(
            OptimizedTrainStepProcessContext.SourceEnvironment[SnapshotSourceContext.CommitEnvironmentVariable],
            snapshot.GetProperty("producer_identity").GetProperty("source").GetProperty("commit").GetString()
        );
        Assert.Equal(
            OptimizedTrainStepProcessContext.SourceEnvironment[SnapshotSourceContext.TreeEnvironmentVariable],
            snapshot.GetProperty("producer_identity").GetProperty("source").GetProperty("tree").GetString()
        );
        Assert.Equal(
            inputSha256,
            snapshot.GetProperty("input_artifact_identities")[0].GetProperty("sha256").GetString()
        );
        Assert.Equal(targetSha256, snapshot.GetProperty("target_artifact_identity").GetProperty("sha256").GetString());
    }

    internal static void RequireReportOutputs(JsonElement report, Func<string, string> outputPath)
    {
        foreach (JsonElement artifact in report.GetProperty("outputs").EnumerateArray())
        {
            byte[] bytes = File.ReadAllBytes(outputPath(artifact.GetProperty("name").GetString()!));
            Assert.Equal(
                bytes.Length.ToString(CultureInfo.InvariantCulture),
                artifact.GetProperty("byte_count").GetString()
            );
            Assert.Equal(Convert.ToHexStringLower(SHA256.HashData(bytes)), artifact.GetProperty("sha256").GetString());
        }
    }
}
