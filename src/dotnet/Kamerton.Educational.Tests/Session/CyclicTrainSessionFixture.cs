using System;
using System.Diagnostics;
using System.IO;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using Kamerton.Contracts.V1;
using Kamerton.Educational.Runner;
using Kamerton.Educational.Runner.Train;
using Kamerton.Educational.Tests.ApplyOptimizer;
using Kamerton.Educational.Tests.Runner;
using Kamerton.Educational.Tests.Train;
using Kamerton.RunnerSupport;
using Kamerton.RunnerSupport.Session;
using Kamerton.SnapshotArtifacts;
using Kamerton.TestSupport.Runner;
using Xunit;

namespace Kamerton.Educational.Tests.Session;

/// <summary>Captured exit code, framed responses and stderr output from one live cyclic session run.</summary>
internal sealed record LiveCyclicSessionResult(int ExitCode, JsonElement[] Frames, string Stderr);

/// <summary>Shared request-construction and process-pipe helpers for educational cyclic train session tests.</summary>
internal static class CyclicTrainSessionFixture
{
    internal static TrainOperationTestContext CreateUnrolled(ApplyOptimizerTestContext source, int stepCount)
    {
        TrainOperationTestContext unrolled = new(source, stepCount);
        CyclicTrainSessionAssertions.PopulateUnrolledTargets(stepCount, unrolled.SetTarget);
        return unrolled;
    }

    internal static TrainOperationTestContext CreateCyclic(ApplyOptimizerTestContext source, int stepLimit)
    {
        TrainOperationTestContext cyclic = new(source, CyclicTrainSessionAssertions.Targets.Length);
        CyclicTrainSessionAssertions.PopulateCyclicTargets(cyclic.SetTarget);
        cyclic.Context.WriteArtifact(
            TrainSequenceContract.ControlRole,
            CyclicTrainSessionAssertions.FormatControlBytes(stepLimit),
            ProtocolConstants.ContractId,
            "application/json"
        );
        return cyclic;
    }

    internal static IOrdinarySessionOperation AdmitPreparedTrain(TrainOperationTestContext cyclic, int declaredWork)
    {
        RunnerDispatchRequest dispatch = cyclic.AdmitDispatch();
        return TrainOperation
            .PrepareSession(
                dispatch.Invocation,
                dispatch.Request,
                dispatch.RequestSha256,
                dispatch.PublicationPlan,
                dispatch.Execution,
                declaredWork
            )
            .Operation;
    }

    internal static async Task<LiveCyclicSessionResult> RunLiveCyclicSession(
        TrainOperationTestContext cyclic,
        SessionSourceFixture carrier,
        int workLimit,
        int[] runCounts
    )
    {
        string isolated = RunnerTestContext.CreateTestDirectory();
        try
        {
            using Process process = StartSessionProcess(cyclic, carrier, isolated);
            try
            {
                CancellationToken ct = TestContext.Current.CancellationToken;
                Task<string> stderr = process.StandardError.ReadToEndAsync(ct);
                Task<byte[]> stdout = Task.Run(() => ReadAllBytes(process.StandardOutput.BaseStream), ct);
                Task write = Task.Run(
                    () =>
                    {
                        WriteCommandSequence(process.StandardInput.BaseStream, cyclic, workLimit, runCounts);
                        process.StandardInput.Close();
                    },
                    ct
                );
                try
                {
                    await Task.WhenAll(write, stderr, stdout, process.WaitForExitAsync(ct))
                        .WaitAsync(TimeSpan.FromSeconds(30), ct);
                    byte[] stdoutBytes = await stdout;
                    JsonElement[] frames = [];
                    if (stdoutBytes.Length > 0)
                    {
                        using MemoryStream responseStream = new(stdoutBytes);
                        frames = SessionControlFixture.Responses(responseStream);
                    }
                    return new LiveCyclicSessionResult(process.ExitCode, frames, await stderr);
                }
                catch (Exception error)
                {
                    if (!process.HasExited)
                    {
                        process.Kill(entireProcessTree: true);
                        _ = process.WaitForExit(5000);
                    }
                    string capturedStderr = await ReadStderrBestEffort(stderr);
                    throw new InvalidOperationException(
                        $"Live cyclic session failed before completion. Stderr: {capturedStderr}",
                        error
                    );
                }
            }
            finally
            {
                if (!process.HasExited)
                {
                    process.Kill(entireProcessTree: true);
                    _ = process.WaitForExit(5000);
                }
            }
        }
        finally
        {
            Directory.Delete(isolated, recursive: true);
        }
    }

    private static Process StartSessionProcess(
        TrainOperationTestContext cyclic,
        SessionSourceFixture carrier,
        string isolated
    )
    {
        string canonical = RunnerProcessParityTests.CanonicalEngineExecutable();
        ProcessStartInfo start = new(Path.Combine(isolated, Path.GetFileName(canonical)))
        {
            WorkingDirectory = cyclic.Context.DirectoryPath,
            UseShellExecute = false,
            RedirectStandardInput = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
        };
        foreach (string arg in new[] { "train", "--session", "--report", cyclic.Context.ReportPath })
        {
            start.ArgumentList.Add(arg);
        }
        start.Environment[OrdinarySessionSourceArtifact.ReferenceEnvironmentVariable] = carrier.Reference;
        start.Environment[SnapshotSourceContext.TreeEnvironmentVariable] = SessionSourceFixture.Tree;
        start.Environment.Remove(SnapshotSourceContext.CommitEnvironmentVariable);
        return RunnerProcessParityTests.StartIsolatedRunner(canonical, isolated, start);
    }

    private static void WriteCommandSequence(
        Stream stdin,
        TrainOperationTestContext cyclic,
        int workLimit,
        int[] runCounts
    )
    {
        object openFrame = new
        {
            kind = "open",
            request = cyclic.Context.Request,
            sequence = 0,
            session_id = SessionSourceFixture.Nonce,
            session_work_limit = workLimit,
        };
        if (runCounts.Length == 0)
        {
            OrdinarySessionWire.Write(stdin, openFrame);
            return;
        }
        object[] frames =
        [
            openFrame,
            new
            {
                kind = "run",
                sequence = 1,
                work_count = runCounts[0],
            },
            new { kind = "empty", sequence = 2 },
            new
            {
                kind = "run",
                sequence = 3,
                work_count = runCounts[1],
            },
            new { kind = "finish", sequence = 4 },
        ];
        foreach (object frame in frames)
        {
            OrdinarySessionWire.Write(stdin, frame);
        }
    }

    private static async Task<string> ReadStderrBestEffort(Task<string> stderr)
    {
        try
        {
            return await stderr.WaitAsync(TimeSpan.FromSeconds(2));
        }
        catch (Exception)
        {
            return "<stderr unavailable>";
        }
    }

    private static byte[] ReadAllBytes(Stream stream)
    {
        using MemoryStream buffer = new();
        stream.CopyTo(buffer);
        return buffer.ToArray();
    }
}
