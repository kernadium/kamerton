using System;
using System.Diagnostics;
using System.IO;
using System.Text;
using System.Threading.Tasks;
using Kamerton.TestSupport.StoredAnswerComparison;
using Xunit;

namespace Kamerton.Educational.Tests.StoredAnswerComparison;

/// <summary>
/// Regression tests verifying timed stdin writes, stderr reporting on early child failure or timeout,
/// and streaming UTF-8 byte-bound enforcement in the shared canonical judge transport.
/// </summary>
public sealed class CanonicalStoredAnswerTransportTests
{
    private const int LargePipePayloadBytes = 262_144;

    /// <summary>
    /// An early child ImportError before reading a >64 KiB stdin payload must not hang and must report stderr.
    /// </summary>
    [Fact]
    public async Task ShouldReportStderrAndNotHangWhenChildFailsBeforeReadingLargeStdin()
    {
        // Given: a child that immediately raises ImportError to stderr without reading stdin, and a 256 KiB payload.
        ProcessStartInfo startInfo = CanonicalStoredAnswerTransport.Current.CreatePythonStartInfo(
            "import sys\nsys.stderr.write('ImportError: simulated_missing_judge_module\\n')\nsys.stderr.flush()\nsys.exit(1)\n"
        );
        byte[] largePayload = Encoding.UTF8.GetBytes(new string('a', LargePipePayloadBytes));

        // When: the transport runs the child with a large stdin payload.
        InvalidOperationException error = await Assert.ThrowsAsync<InvalidOperationException>(() =>
            CanonicalJudgeProcess.ExecuteAsync(
                startInfo,
                largePayload,
                timeoutMilliseconds: 10_000,
                maximumOutputByteCount: 4096
            )
        );

        // Then: the failure reports the exact stderr traceback instead of losing it to a broken pipe.
        Assert.Contains("ImportError: simulated_missing_judge_module", error.Message, StringComparison.Ordinal);
    }

    /// <summary>
    /// A child that stalls before reading a >64 KiB stdin payload must be killed on timeout and surface stderr.
    /// </summary>
    [Fact]
    public async Task ShouldEnforceTimeoutAndReportStderrWhenChildStallsBeforeReadingLargeStdin()
    {
        // Given: a child that prints to stderr and sleeps without draining stdin, fed a 256 KiB payload.
        ProcessStartInfo startInfo = CanonicalStoredAnswerTransport.Current.CreatePythonStartInfo(
            "import sys, time\nsys.stderr.write('stalled_before_stdin_marker\\n')\nsys.stderr.flush()\ntime.sleep(120)\n"
        );
        byte[] largePayload = Encoding.UTF8.GetBytes(new string('b', LargePipePayloadBytes));

        // When: the transport enforces the configured timeout covering the stdin write.
        // The outer hang guard must not supply the exception expected from the transport.
        TimeoutException error = await Assert
            .ThrowsAsync<TimeoutException>(() =>
                CanonicalJudgeProcess.ExecuteAsync(
                    startInfo,
                    largePayload,
                    timeoutMilliseconds: 5_000,
                    maximumOutputByteCount: 4096
                )
            )
            .WaitAsync(TimeSpan.FromSeconds(60), TestContext.Current.CancellationToken);

        // Then: the distinct transport timeout preserves the stderr diagnostic line.
        Assert.Contains("stalled_before_stdin_marker", error.Message, StringComparison.Ordinal);
    }

    /// <summary>
    /// Output bounds must be enforced while streaming raw UTF-8 bytes rather than on post-buffered UTF-16 chars.
    /// </summary>
    [Fact]
    public async Task ShouldEnforceStreamingUtf8ByteBoundWhenMultibyteOutputExceedsBytesButNotChars()
    {
        // Given: 100 two-byte UTF-8 characters (200 bytes > 150-byte limit, while 100 chars <= 150).
        ProcessStartInfo startInfo = CanonicalStoredAnswerTransport.Current.CreatePythonStartInfo(
            "import sys\nsys.stdout.buffer.write(('\\u00e9' * 100).encode('utf-8'))\nsys.stdout.buffer.flush()\n"
        );

        // When: the transport reads stdout with a 150-byte limit.
        InvalidDataException error = await Assert.ThrowsAsync<InvalidDataException>(() =>
            CanonicalJudgeProcess.ExecuteAsync(startInfo, [], timeoutMilliseconds: 10_000, maximumOutputByteCount: 150)
        );

        // Then: the streaming byte bound rejects the response immediately.
        Assert.Contains("150 bytes", error.Message, StringComparison.Ordinal);
    }
}
