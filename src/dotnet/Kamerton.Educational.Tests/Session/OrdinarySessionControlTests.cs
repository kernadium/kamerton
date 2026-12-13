using System;
using System.IO;
using System.Security.Cryptography;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using Kamerton.RunnerSupport.Session;
using Kamerton.TestSupport.Runner;
using Xunit;

namespace Kamerton.Educational.Tests.Session;

/// <summary>New closed wire, counter and completion-fence controls, independent of engine arithmetic.</summary>
public sealed class OrdinarySessionControlTests
{
    /// <summary>Forward FINISH retains the actual positive prefix rather than claiming the declared maximum.</summary>
    /// <param name="workLimit">The declared upper bound for the forward session.</param>
    [Theory]
    [InlineData(2, Label = "partial-forward-prefix")]
    [InlineData(int.MaxValue, Label = "maximum-open-with-one-completed-unit")]
    public void ShouldReportActualForwardWorkWhenFinishPrecedesTheDeclaredMaximum(int workLimit)
    {
        // Given: A fixed-size control fixture, one completed unit and a larger declared upper bound.
        using SessionControlFixture operation = new(workLimit);
        using MemoryStream input = SessionControlFixture.Commands(
            new
            {
                kind = "run",
                sequence = 1,
                work_count = 1,
            },
            new { kind = "finish", sequence = 2 }
        );
        using MemoryStream output = new();
        // When: Forward FINISH reaches EOF after that actual completion fence.
        SessionControlFixture.Serve(input, output, operation, "forward");
        JsonElement[] frames = SessionControlFixture.Responses(output);
        // Then: READY retains the maximum while FINISHED records one actual unit and one publication.
        Assert.Equal(workLimit, frames[0].GetProperty("session_work_limit").GetInt32());
        Assert.Equal(1, frames[2].GetProperty("completed_total_work").GetInt32());
        Assert.Equal("finished", frames[2].GetProperty("kind").GetString());
        Assert.Equal(1, operation.Completed);
        Assert.Equal(1, operation.Publications);
    }

    /// <summary>Zero work remains invalid for either verb and partial training remains invalid.</summary>
    /// <param name="verb">The protocol verb under test.</param>
    /// <param name="completed">The completed work prefix before FINISH.</param>
    [Theory]
    [InlineData("forward", 0, Label = "zero-forward-work")]
    [InlineData("train", 0, Label = "zero-training-work")]
    [InlineData("train", 1, Label = "partial-training-prefix")]
    public void ShouldRefuseFinalPublicationWhenCompletedWorkDoesNotPermitFinish(string verb, int completed)
    {
        // Given: A two-unit allowance with either zero work or an incomplete training prefix.
        using SessionControlFixture operation = new();
        using MemoryStream input =
            completed == 0
                ? SessionControlFixture.Commands(new { kind = "finish", sequence = 1 })
                : SessionControlFixture.Commands(
                    new
                    {
                        kind = "run",
                        sequence = 1,
                        work_count = 1,
                    },
                    new { kind = "finish", sequence = 2 }
                );
        using MemoryStream output = new();
        // When: FINISH checks the completed prefix under the unchanged per-verb completion rules.
        Assert.Throws<ArgumentException>(() => SessionControlFixture.Serve(input, output, operation, verb));
        // Then: Neither the control fixture nor the wire claims a final publication.
        Assert.Equal(completed, operation.Completed);
        Assert.Equal(0, operation.Publications);
        Assert.DoesNotContain(SessionControlFixture.Responses(output), frame =>
            frame.GetProperty("kind").GetString() == "finished"
        );
    }

    /// <summary>Binding uses the received slice and framing never consumes the next message.</summary>
    [Fact]
    public void ShouldBindRawRequestWhenFramesAreReadSeparately()
    {
        // Given: an OPEN carrying the exact canonical ordinary request slice.
        OrdinarySessionOpen opening = SessionControlFixture.Open();
        byte[] expected = "{\"fixture\":\"ordinary-request-byte-slice\"}"u8.ToArray();
        using MemoryStream input = SessionControlFixture.Commands(
            new { kind = "empty", sequence = 1 },
            new { kind = "finish", sequence = 2 }
        );
        // When: the first complete frame is read without scanning ahead.
        JsonElement first = OrdinarySessionJson.Parse(OrdinarySessionWire.Read(input));
        // Then: the raw request is bound and the next frame remains independently readable.
        Assert.Equal(expected, opening.RequestBytes.ToArray());
        Assert.Equal(Convert.ToHexStringLower(SHA256.HashData(expected)), opening.RequestSha256);
        Assert.Equal("empty", first.GetProperty("kind").GetString());
        Assert.Equal(
            "finish",
            OrdinarySessionJson.Parse(OrdinarySessionWire.Read(input)).GetProperty("kind").GetString()
        );
    }

    /// <summary>Empty controls preserve state while publication requires the entire admitted prefix.</summary>
    [Fact]
    public void ShouldPreserveStateWhenEmptyControlsSeparateRuns()
    {
        // Given: two real work admissions separated by empty control exchanges.
        using SessionControlFixture operation = new();
        using MemoryStream input = SessionControlFixture.Commands(
            new { kind = "empty", sequence = 1 },
            new
            {
                kind = "run",
                sequence = 2,
                work_count = 1,
            },
            new { kind = "empty", sequence = 3 },
            new
            {
                kind = "run",
                sequence = 4,
                work_count = 1,
            },
            new { kind = "finish", sequence = 5 }
        );
        using MemoryStream output = new();
        // When: the exact full prefix is completed and FINISH reaches EOF.
        SessionControlFixture.Serve(input, output, operation);
        JsonElement[] frames = SessionControlFixture.Responses(output);
        // Then: empty controls change neither the completed count nor the publication count.
        Assert.Equal(2, operation.Completed);
        Assert.Equal(1, operation.Publications);
        Assert.Equal(6, frames.Length);
        Assert.Equal("empty", frames[1].GetProperty("kind").GetString());
        Assert.Equal(1, frames[2].GetProperty("completed_total_work").GetInt32());
        Assert.Equal(2, frames[4].GetProperty("completed_total_work").GetInt32());
        Assert.Equal("finished", frames[5].GetProperty("kind").GetString());
        Assert.All(frames, frame =>
            Assert.Equal(SessionSourceFixture.Nonce, frame.GetProperty("session_id").GetString())
        );
    }

    /// <summary>A blocked completion fence cannot produce an early successful work acknowledgment.</summary>
    /// <param name="forward">Whether the session runs forward rather than train.</param>
    [Theory]
    [InlineData(false, Label = "exact-training-completion-fence")]
    [InlineData(true, Label = "partial-forward-completion-fence")]
    public async Task ShouldDelayAcknowledgmentWhenCompletionHasNotReturned(bool forward)
    {
        // Given: a completion fence that deliberately blocks the admitted work callback.
        using ManualResetEventSlim entered = new();
        using ManualResetEventSlim release = new();
        using SessionControlFixture operation = new()
        {
            BeforeRun = _ =>
            {
                entered.Set();
                Assert.True(release.Wait(TimeSpan.FromSeconds(10), TestContext.Current.CancellationToken));
            },
        };
        int workCount = forward ? 1 : 2;
        using MemoryStream input = SessionControlFixture.Commands(
            new
            {
                kind = "run",
                sequence = 1,
                work_count = workCount,
            },
            new { kind = "finish", sequence = 2 }
        );
        using MemoryStream output = new();
        Task server = Task.Run(
            () => SessionControlFixture.Serve(input, output, operation, forward ? "forward" : "train"),
            TestContext.Current.CancellationToken
        );
        // When: the operation is inside that fence, output is quiescent after READY.
        Assert.True(entered.Wait(TimeSpan.FromSeconds(10), TestContext.Current.CancellationToken));
        byte[] pending = output.ToArray();
        release.Set();
        await server;
        // Then: no completed acknowledgment preceded the actual completion boundary.
        using MemoryStream beforeCompletion = new(pending);
        Assert.Single(SessionControlFixture.Responses(beforeCompletion));
        Assert.Equal(3, SessionControlFixture.Responses(output).Length);
    }

    /// <summary>First failure ends the sequence before publication or a failed-unit acknowledgment.</summary>
    [Fact]
    public void ShouldStopWithoutPublicationWhenAMiddleRunFails()
    {
        // Given: a callback that fails on the second admitted unit of work.
        using SessionControlFixture operation = new();
        operation.BeforeRun = _ =>
        {
            if (operation.Completed == 1)
            {
                throw new ArithmeticException("planted completion failure");
            }
        };
        using MemoryStream input = SessionControlFixture.Commands(
            new
            {
                kind = "run",
                sequence = 1,
                work_count = 1,
            },
            new
            {
                kind = "run",
                sequence = 2,
                work_count = 1,
            },
            new { kind = "finish", sequence = 3 }
        );
        using MemoryStream output = new();
        // When: the failure occurs before the second completion fence returns.
        Assert.Throws<ArithmeticException>(() => SessionControlFixture.Serve(input, output, operation));
        // Then: only the first completed unit is acknowledged and no final publication occurs.
        Assert.Equal(1, operation.Completed);
        Assert.Equal(0, operation.Publications);
        Assert.Equal(2, SessionControlFixture.Responses(output).Length);
    }

    /// <summary>Invalid controls refuse before entering the operation callback.</summary>
    /// <param name="command">The invalid JSON control command payload.</param>
    [Theory]
    [InlineData("{\"kind\":\"run\",\"sequence\":2,\"work_count\":1}", Label = "wrong-sequence")]
    [InlineData("{\"kind\":\"run\",\"sequence\":1,\"work_count\":true}", Label = "boolean-count")]
    [InlineData("{\"kind\":\"run\",\"sequence\":1,\"work_count\":3}", Label = "per-run-overrun")]
    [InlineData("{\"kind\":\"finish\",\"sequence\":1}", Label = "early-finish")]
    [InlineData("{\"kind\":\"unknown\",\"sequence\":1}", Label = "unknown-kind")]
    public void ShouldRefuseBeforeWorkWhenControlIsInvalid(string command)
    {
        // Given: a closed control violating sequence, count, kind or complete-prefix requirements.
        using SessionControlFixture operation = new();
        using MemoryStream input = new();
        using JsonDocument document = JsonDocument.Parse(command);
        OrdinarySessionWire.Write(input, document.RootElement);
        input.Position = 0;
        using MemoryStream output = new();
        // When: the invalid control is consumed after READY.
        Exception? error = Record.Exception(() => SessionControlFixture.Serve(input, output, operation));
        // Then: it is terminal before any work or publication acknowledgment.
        Assert.NotNull(error);
        Assert.Equal(0, operation.Completed);
        Assert.Equal(0, operation.Publications);
        Assert.Single(SessionControlFixture.Responses(output));
    }

    /// <summary>FINISH must be the final bytes before ordinary report-last publication.</summary>
    /// <param name="forward">Whether the session runs forward rather than train.</param>
    [Theory]
    [InlineData(false, Label = "complete-training-with-trailing-byte")]
    [InlineData(true, Label = "partial-forward-with-trailing-byte")]
    public void ShouldRefusePublicationWhenFinishHasTrailingBytes(bool forward)
    {
        // Given: a complete prefix with bytes after its terminal FINISH frame.
        using SessionControlFixture operation = new();
        int completed = forward ? 1 : 2;
        using MemoryStream input = SessionControlFixture.Commands(
            new
            {
                kind = "run",
                sequence = 1,
                work_count = completed,
            },
            new { kind = "finish", sequence = 2 }
        );
        input.Position = input.Length;
        input.WriteByte(0);
        input.Position = 0;
        using MemoryStream output = new();
        // When: FINISH checks the half-closed command stream.
        Assert.Throws<InvalidDataException>(() =>
            SessionControlFixture.Serve(input, output, operation, forward ? "forward" : "train")
        );
        // Then: completed work is retained but no final ordinary artifact is published.
        Assert.Equal(completed, operation.Completed);
        Assert.Equal(0, operation.Publications);
    }
}
