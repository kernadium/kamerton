using System;
using System.Diagnostics;
using System.IO;
using System.Runtime.InteropServices;
using System.Text.Json;
using System.Threading.Tasks;
using Kamerton.RunnerSupport.Session;
using Kamerton.TestSupport.Runner;
using Xunit;

namespace Kamerton.Educational.Tests.Session;

/// <summary>Actual process-descriptor isolation under a native stdout write larger than a pipe buffer.</summary>
public sealed partial class OrdinarySessionProcessChannelTests
{
    private const string ChildMarker = "KAMERTON_TEST_SESSION_CHANNEL_CHILD";

    /// <summary>Native stdout and test-runner shutdown output cannot contaminate the private framed channel.</summary>
    [Fact]
    public async Task ShouldIsolateTheWireWhenNativeStdoutExceedsThePipeBuffer()
    {
        // Given: a separate real test executable, never a production test hook or altered engine doorway.
        if (Environment.GetEnvironmentVariable(ChildMarker) == "1")
        {
            ServeChild();
            return;
        }
        ProcessStartInfo start = ChildStart();
        using Process process = Process.Start(start)
            ?? throw new InvalidOperationException("Process-channel fixture did not start.");
        Task<string> error = process.StandardError.ReadToEndAsync(TestContext.Current.CancellationToken);
        try
        {
            // When: native puts fills stdout before READY, the inherited process descriptor already targets drained
            // stderr.
            OrdinarySessionWire.Write(
                process.StandardInput.BaseStream,
                new
                {
                    kind = "open",
                    request = new { fixture = "process-channel-control" },
                    sequence = 0,
                    session_id = SessionSourceFixture.Nonce,
                    session_work_limit = 2,
                }
            );
            OrdinarySessionWire.Write(
                process.StandardInput.BaseStream,
                new
                {
                    kind = "run",
                    sequence = 1,
                    work_count = 2,
                }
            );
            OrdinarySessionWire.Write(process.StandardInput.BaseStream, new { kind = "finish", sequence = 2 });
            process.StandardInput.Close();
            byte[] output = await Task.Run(
                    () => ReadAll(process.StandardOutput.BaseStream),
                    TestContext.Current.CancellationToken
                )
                .WaitAsync(TimeSpan.FromSeconds(20), TestContext.Current.CancellationToken);
            await process.WaitForExitAsync(TestContext.Current.CancellationToken);
            string diagnostic = await error;
            // Then: the public stdout contains only three exact frames and every native diagnostic byte is on stderr.
            Assert.Equal(0, process.ExitCode);
            using MemoryStream frames = new(output);
            JsonElement[] responses = SessionControlFixture.Responses(frames);
            Assert.Equal(3, responses.Length);
            Assert.Equal("ready", responses[0].GetProperty("kind").GetString());
            Assert.Equal("finished", responses[2].GetProperty("kind").GetString());
            Assert.Contains(new string('x', 131072), diagnostic, StringComparison.Ordinal);
        }
        finally
        {
            if (!process.HasExited)
            {
                process.Kill(entireProcessTree: true);
                Assert.True(process.WaitForExit(5000));
            }
        }
    }

    /// <summary>
    /// Starts this same test in a child process that serves the session, with all three streams redirected.
    /// </summary>
    private static ProcessStartInfo ChildStart()
    {
        string executable = Path.Combine(AppContext.BaseDirectory, "Kamerton.Educational.Tests");
        ProcessStartInfo start = new(executable)
        {
            UseShellExecute = false,
            RedirectStandardInput = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
        };
        start.Environment[ChildMarker] = "1";
        foreach (
            string argument in new[]
            {
                "-method",
                typeof(OrdinarySessionProcessChannelTests).FullName
                    + "."
                    + nameof(ShouldIsolateTheWireWhenNativeStdoutExceedsThePipeBuffer),
                "-reporter",
                "silent",
                "-noAutoReporters",
                "-noLogo",
                "-noColor",
            }
        )
        {
            start.ArgumentList.Add(argument);
        }
        return start;
    }

    private static byte[] ReadAll(Stream stream)
    {
        using MemoryStream result = new();
        stream.CopyTo(result);
        return result.ToArray();
    }

    private static void ServeChild()
    {
        using OrdinarySessionProcessChannels channels = OrdinarySessionProcessChannels.Capture();
        Assert.True(NativePuts(new string('x', 131072)) >= 0);
        Assert.Equal(0, NativeFlush(0));
        OrdinarySessionOpen opening = OrdinarySessionOpen.Read(OrdinarySessionWire.Read(channels.Input));
        using SessionControlFixture operation = new();
        OrdinarySessionExecution.Serve(
            channels.Input,
            channels.Output,
            opening,
            "train",
            operation,
            JsonSerializer.SerializeToElement(new { fixture = "not-source-proof" })
        );
    }

    [LibraryImport("libc", EntryPoint = "puts", StringMarshalling = StringMarshalling.Utf8)]
    [DefaultDllImportSearchPaths(DllImportSearchPath.SafeDirectories)]
    private static partial int NativePuts(string text);

    [LibraryImport("libc", EntryPoint = "fflush")]
    [DefaultDllImportSearchPaths(DllImportSearchPath.SafeDirectories)]
    private static partial int NativeFlush(nint stream);
}
