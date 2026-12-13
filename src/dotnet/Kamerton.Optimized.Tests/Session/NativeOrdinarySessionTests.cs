using System;
using System.Collections.Generic;
using System.IO;
using System.IO.Pipes;
using System.Text.Json;
using System.Threading.Tasks;
using Kamerton.Contracts.V1;
using Kamerton.Optimized.Tests.Forward;
using Kamerton.Optimized.Tests.Train;
using Kamerton.RunnerSupport.Session;
using Kamerton.TestSupport.Runner;
using Xunit;

namespace Kamerton.Optimized.Tests.Session;

/// <summary>New actual optimized apphost session controls over independently built tiny native inputs.</summary>
public sealed class NativeOrdinarySessionTests
{
    /// <summary>
    /// Malformed wire data maps to the existing IO class before OPEN and after private numerical work.
    /// </summary>
    [Theory]
    [InlineData(true, Label = "invalid-frame-before-ready")]
    [InlineData(false, Label = "invalid-frame-after-private-prefix")]
    public async Task ShouldRetireSessionWithoutStatePublicationWhenFrameDataIsInvalid(bool beforeReady)
    {
        // Given: A complete train request and an invalid zero-length frame at either session boundary.
        using OptimizedTrainProcessContext context = new(count: 2);
        Dictionary<string, byte[]> before = context.Process.InputBytes();
        using NativeSessionClient session = new(
            context.Process.DirectoryPath,
            context.Process.ReportPath,
            context.Process.Request,
            2,
            malformedOpening: beforeReady
        );
        // When: The actual apphost reads invalid wire bytes, possibly after a successful private first step.
        if (beforeReady)
        {
            await Assert.ThrowsAsync<EndOfStreamException>(session.Ready);
        }
        else
        {
            _ = await session.Ready();
            Assert.Equal(1, (await session.Run(1)).GetProperty("completed_total_work").GetInt32());
            Assert.False(File.Exists(context.Process.ReportPath));
            await Assert.ThrowsAsync<EndOfStreamException>(session.InvalidFrame);
        }
        int exit = await session.Exit();
        // Then: The child retires with IO exit4, never a crash/FINISH or partial final-state publication.
        Assert.Equal(4, exit);
        OptimizedForwardOperationTests.RequireInputsUnchanged(before);
        OptimizedForwardFailureTests.RequireNoOutputs(context.Process);
        if (beforeReady)
        {
            Assert.False(File.Exists(context.Process.ReportPath));
        }
        else
        {
            OptimizedForwardVariantTests.RequireReport(
                context.Process,
                "io_or_format_error",
                4,
                "invalid_training_artifact",
                null
            );
            OptimizedTrainFailureTests.RequireEmptyFailure(context.Process, 4, authenticated: true);
        }
    }

    /// <summary>Split controls retain the exact complete native train trajectory and ordinary final state.</summary>
    [Fact]
    public async Task ShouldMatchWholeOrdinaryTrainWhenWarmWorkIsSplitIntoRuns()
    {
        // Given: identical two-step BF16 native initial states and ordinary requests.
        using OptimizedTrainProcessContext whole = new(bfloat16: true, count: 2);
        using OptimizedTrainProcessContext split = new(bfloat16: true, count: 2);
        using NativeSessionClient session = new(
            split.Process.DirectoryPath,
            split.Process.ReportPath,
            split.Process.Request,
            2
        );
        // When: one real session performs empty controls and two actual optimizer commits before FINISH.
        JsonElement ready = await session.Ready();
        Assert.Equal("ready", ready.GetProperty("kind").GetString());
        Assert.Equal(
            ProtocolJson.CanonicalSha256(SessionSourceFixture.Canonical(split.Process.Request)),
            ready.GetProperty("initial_request_sha256").GetString()
        );
        _ = await session.Empty();
        _ = await session.Run(1);
        Assert.False(File.Exists(split.Process.ReportPath));
        _ = await session.Empty();
        Assert.Equal(2, (await session.Run(1)).GetProperty("completed_total_work").GetInt32());
        JsonElement finished = await session.Finish();
        Assert.Equal(0, await session.Exit());
        Assert.Equal(0, await whole.Run());
        // Then: every final state byte and every retained train-step witness equals whole ordinary execution.
        foreach (string role in OptimizedTrainOperationTests.StateRoles)
        {
            Assert.Equal(
                File.ReadAllBytes(whole.Process.OutputPath(role)),
                File.ReadAllBytes(split.Process.OutputPath(role))
            );
        }
        using JsonDocument expected = JsonDocument.Parse(File.ReadAllBytes(whole.Process.ReportPath));
        using JsonDocument actual = JsonDocument.Parse(File.ReadAllBytes(split.Process.ReportPath));
        Assert.Equal(
            expected.RootElement.GetProperty("provenance").GetProperty("train_steps").GetRawText(),
            actual.RootElement.GetProperty("provenance").GetProperty("train_steps").GetRawText()
        );
        Assert.Equal("finished", finished.GetProperty("kind").GetString());
        Assert.Equal(
            ProtocolJson.CanonicalSha256(File.ReadAllBytes(split.Process.ReportPath)),
            finished.GetProperty("report").GetProperty("sha256").GetString()
        );
    }

    /// <summary>A genuine finite-input numeric overflow in a later step ends the native session with exit3.</summary>
    [Fact]
    public async Task ShouldRefuseFinalPublicationWhenAMiddleNumericStepFails()
    {
        // Given: a valid second BF16 target whose actual FP32 squared loss overflows during execution.
        using OptimizedTrainProcessContext context = new(bfloat16: true, count: 2);
        context.SetTarget(1, [1.0e30F, 1.0e30F, 1.0e30F, 1.0e30F]);
        using NativeSessionClient session = new(
            context.Process.DirectoryPath,
            context.Process.ReportPath,
            context.Process.Request,
            2
        );
        _ = await session.Ready();
        Assert.Equal(1, (await session.Run(1)).GetProperty("completed_total_work").GetInt32());
        // When: the second native callback fails before successful completion.
        await Assert.ThrowsAsync<EndOfStreamException>(() => session.Run(1));
        int exit = await session.Exit();
        // Then: the existing numeric-failure report is terminal, with no final state or successful FINISH.
        Assert.Equal(3, exit);
        using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(context.Process.ReportPath));
        Assert.Equal(3, report.RootElement.GetProperty("exit_code").GetInt32());
        Assert.Empty(report.RootElement.GetProperty("outputs").EnumerateArray());
        foreach (string role in OptimizedTrainOperationTests.StateRoles)
        {
            Assert.False(File.Exists(context.Process.OutputPath(role)));
        }
    }

    /// <summary>Draining stdout after an accepted OPEN observes the emitted READY frame.</summary>
    [Fact]
    public async Task ShouldCountEmittedResponseFramesWhenDrainFollowsOpen()
    {
        // Given: a valid train session whose apphost emits READY before stdin closes.
        using OptimizedTrainProcessContext context = new(count: 2);
        using NativeSessionClient session = new(
            context.Process.DirectoryPath,
            context.Process.ReportPath,
            context.Process.Request,
            2
        );

        // When: the test client drains stdout without consuming READY first.
        int frameCount = await session.ReadAllResponseFrameCount();
        int exit = await session.Exit();

        // Then: the drained count observes the emitted READY frame and the session exits cleanly on EOF.
        Assert.Equal(1, frameCount);
        Assert.Equal(4, exit);
    }

    /// <summary>
    /// Response-stream draining accepts payloads up to the exact byte cap and refuses one byte over the cap.
    /// </summary>
    [Theory]
    [InlineData(false, Label = "exact-byte-cap")]
    [InlineData(true, Label = "one-byte-over-cap")]
    public async Task ShouldEnforceDrainByteBoundWhenResponseStreamMatchesOrExceedsCap(bool exceedByOne)
    {
        // Given: one framed READY payload whose exact wire length defines the explicit drain byte cap.
        using MemoryStream framed = new();
        OrdinarySessionWire.Write(framed, new { kind = "ready" });
        int exactByteCount = checked((int)framed.Length);
        using MemoryStream stream = exceedByOne
            ? new MemoryStream(new byte[exactByteCount + 1])
            : new MemoryStream(framed.ToArray());

        // When: the drain helper reads the stream under the exact wire-length byte cap.
        Task<JsonElement[]> drain = SessionSourceFixture.DrainResponseFramesAsync(
            stream,
            TimeSpan.FromSeconds(5),
            maximumBytes: exactByteCount,
            cancellationToken: TestContext.Current.CancellationToken
        );

        // Then: the exact boundary decodes READY while one extra byte refuses with the exact budget message.
        if (exceedByOne)
        {
            InvalidDataException drainError = await Assert.ThrowsAsync<InvalidDataException>(() => drain);
            Assert.Equal("Ordinary session response stream exceeds the test drain budget.", drainError.Message);
            return;
        }

        JsonElement frame = Assert.Single(await drain);
        Assert.Equal("ready", frame.GetProperty("kind").GetString());
    }

    /// <summary>Response-stream draining times out cleanly when the peer pipe stalls without closing.</summary>
    [Fact]
    public async Task ShouldThrowTimeoutExceptionWhenResponseStreamDrainStalls()
    {
        // Given: an open anonymous pipe with no writer bytes and no EOF.
        using AnonymousPipeServerStream stalledWriter = new(PipeDirection.Out);
        using AnonymousPipeClientStream stalledReader = new(PipeDirection.In, stalledWriter.ClientSafePipeHandle);

        // When: draining waits under a short timeout bound.
        TimeoutException timeoutError = await Assert.ThrowsAsync<TimeoutException>(() =>
            SessionSourceFixture.DrainResponseFramesAsync(
                stalledReader,
                TimeSpan.FromMilliseconds(25),
                cancellationToken: TestContext.Current.CancellationToken
            )
        );

        // Then: the linked timeout cancels the read and raises TimeoutException with the exact message.
        Assert.Equal("Ordinary session response stream drain timed out.", timeoutError.Message);
    }
}
