using System;
using System.Diagnostics;
using System.IO;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Threading.Tasks;
using Kamerton.Optimized.Tests.Capability;
using Kamerton.RunnerSupport.Session;
using Kamerton.SnapshotArtifacts;
using Kamerton.TestSupport.Runner;
using Xunit;

namespace Kamerton.Optimized.Tests.Session;

/// <summary>Real apphost transport for new native controls; no timing or source-proof substitute.</summary>
internal sealed class NativeSessionClient : IDisposable
{
    private readonly Process process;
    private readonly Task<string> stderr;
    private long sequence;
    private int receivedFrameCount;

    internal NativeSessionClient(
        string directory,
        string report,
        JsonObject request,
        int workLimit,
        bool malformedOpening = false
    )
    {
        using SessionSourceFixture carrier = new();
        File.WriteAllBytes(Path.Combine(directory, OrdinarySessionSourceArtifact.FileName), carrier.Bytes);
        ProcessStartInfo start = new(OptimizedCapabilityRun.CanonicalExecutable())
        {
            WorkingDirectory = directory,
            UseShellExecute = false,
            RedirectStandardInput = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
        };
        foreach (string argument in new[] { request["verb"]!.GetValue<string>(), "--session", "--report", report })
        {
            start.ArgumentList.Add(argument);
        }
        start.Environment[OrdinarySessionSourceArtifact.ReferenceEnvironmentVariable] = carrier.Reference;
        start.Environment[SnapshotSourceContext.TreeEnvironmentVariable] = SessionSourceFixture.Tree;
        start.Environment.Remove(SnapshotSourceContext.CommitEnvironmentVariable);
        process = Process.Start(start) ?? throw new InvalidOperationException("Native ordinary session did not start.");
        stderr = process.StandardError.ReadToEndAsync(TestContext.Current.CancellationToken);
        if (malformedOpening)
        {
            WriteInvalidFrame();
            return;
        }
        OrdinarySessionWire.Write(
            process.StandardInput.BaseStream,
            new
            {
                kind = "open",
                request,
                sequence = 0,
                session_id = SessionSourceFixture.Nonce,
                session_work_limit = workLimit,
            }
        );
    }

    internal Task<JsonElement> Ready()
    {
        return Read();
    }

    internal Task<JsonElement> Empty()
    {
        OrdinarySessionWire.Write(process.StandardInput.BaseStream, new { kind = "empty", sequence = ++sequence });
        return Read();
    }

    internal Task<JsonElement> Run(int count)
    {
        OrdinarySessionWire.Write(
            process.StandardInput.BaseStream,
            new
            {
                kind = "run",
                sequence = ++sequence,
                work_count = count,
            }
        );
        return Read();
    }

    internal Task<JsonElement> Finish()
    {
        OrdinarySessionWire.Write(process.StandardInput.BaseStream, new { kind = "finish", sequence = ++sequence });
        process.StandardInput.Close();
        return Read();
    }

    internal Task<JsonElement> InvalidFrame()
    {
        WriteInvalidFrame();
        return Read();
    }

    private void WriteInvalidFrame()
    {
        // A zero-length frame is invalid before JSON parsing, whether before OPEN or after READY.
        process.StandardInput.BaseStream.Write(new byte[sizeof(uint)]);
        process.StandardInput.Close();
    }

    internal string StderrText { get; private set; } = string.Empty;

    internal async Task<int> ReadAllResponseFrameCount()
    {
        process.StandardInput.Close();
        JsonElement[] frames = await SessionSourceFixture.DrainResponseFramesAsync(
            process.StandardOutput.BaseStream,
            TimeSpan.FromSeconds(15),
            cancellationToken: TestContext.Current.CancellationToken
        );
        receivedFrameCount += frames.Length;
        return receivedFrameCount;
    }

    internal async Task<int> Exit()
    {
        await process
            .WaitForExitAsync(TestContext.Current.CancellationToken)
            .WaitAsync(TimeSpan.FromSeconds(15), TestContext.Current.CancellationToken);
        StderrText = await stderr;
        return process.ExitCode;
    }

    private async Task<JsonElement> Read()
    {
        byte[] bytes = await Task.Run(
                () => OrdinarySessionWire.Read(process.StandardOutput.BaseStream),
                TestContext.Current.CancellationToken
            )
            .WaitAsync(TimeSpan.FromSeconds(15), TestContext.Current.CancellationToken);
        receivedFrameCount++;
        JsonElement frame = OrdinarySessionJson.Parse(bytes);
        Assert.Equal(SessionSourceFixture.Nonce, frame.GetProperty("session_id").GetString());
        Assert.Equal(sequence, frame.GetProperty("sequence").GetInt64());
        return frame;
    }

    public void Dispose()
    {
        if (!process.HasExited)
        {
            process.Kill(entireProcessTree: true);
            if (!process.WaitForExit(5000))
            {
                throw new TimeoutException("Native session fixture did not join after termination.");
            }
        }
        process.Dispose();
    }
}
