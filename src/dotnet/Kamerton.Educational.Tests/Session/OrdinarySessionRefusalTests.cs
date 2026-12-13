using System;
using System.Buffers.Binary;
using System.IO;
using System.Text.Json;
using Kamerton.RunnerSupport.Session;
using Xunit;

namespace Kamerton.Educational.Tests.Session;

/// <summary>New frame-domain and cumulative-control refusal boundaries.</summary>
public sealed class OrdinarySessionRefusalTests
{
    /// <summary>
    /// Checked cumulative counters refuse an overrun after the largest representable completed allowance.
    /// </summary>
    [Fact]
    public void ShouldStopBeforeFinishWhenCumulativeForwardCountWouldOverflow()
    {
        // Given: A control-only completion fixture, not native work, with one callback at the exact safety bound.
        using SessionControlFixture operation = new(int.MaxValue);
        using MemoryStream input = SessionControlFixture.Commands(
            new
            {
                kind = "run",
                sequence = 1,
                work_count = int.MaxValue,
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
        // When: A second count cannot fit the remaining allowance or the checked integer domain.
        Assert.Throws<OverflowException>(() => SessionControlFixture.Serve(input, output, operation, "forward"));
        // Then: No second callback or final publication occurs; the sole completion count stays exact.
        Assert.Equal(int.MaxValue, operation.Completed);
        Assert.Equal(0, operation.Publications);
        JsonElement[] frames = SessionControlFixture.Responses(output);
        Assert.Equal(2, frames.Length);
        Assert.Equal(int.MaxValue, frames[1].GetProperty("completed_total_work").GetInt32());
    }

    /// <summary>Framing rejects invalid lengths and truncated streams without scanning for another frame.</summary>
    /// <param name="declared">The big-endian frame byte count prefix.</param>
    /// <param name="payloadCount">The number of trailing body bytes written.</param>
    /// <param name="headerCount">The number of length-prefix bytes written.</param>
    [Theory]
    [InlineData(0U, 0, 4, Label = "zero-length")]
    [InlineData(16777217U, 0, 4, Label = "first-excessive-length")]
    [InlineData(uint.MaxValue, 0, 4, Label = "uint32-max-length")]
    [InlineData(1U, 0, 3, Label = "truncated-header")]
    [InlineData(2U, 1, 4, Label = "truncated-body")]
    public void ShouldRefuseBeforeJsonParsingWhenAFrameIsInvalid(uint declared, int payloadCount, int headerCount)
    {
        // Given: an exact byte stream with an invalid prefix or incomplete declared body.
        byte[] header = new byte[sizeof(uint)];
        BinaryPrimitives.WriteUInt32BigEndian(header, declared);
        using MemoryStream stream = new();
        stream.Write(header.AsSpan(0, headerCount));
        stream.Write(new byte[payloadCount]);
        stream.Position = 0;
        // When: the single-frame reader consumes that prefix without resynchronization.
        Exception? failure = Record.Exception(() => OrdinarySessionWire.Read(stream));
        // Then: no invalid body is returned as a successful JSON frame.
        Assert.NotNull(failure);
    }

    /// <summary>Canonical closed JSON rejects duplicate fields and noncanonical or unsafe values.</summary>
    /// <param name="text">The noncanonical JSON control frame text.</param>
    [Theory]
    [InlineData("{\"kind\":\"empty\",\"kind\":\"empty\",\"sequence\":1}", Label = "duplicate-kind")]
    [InlineData(" {\"kind\":\"empty\",\"sequence\":1}", Label = "noncanonical-whitespace")]
    [InlineData("{\"kind\":\"empty\",\"sequence\":9007199254740992}", Label = "unsafe-integer")]
    public void ShouldRefuseControlJsonWhenItsRepresentationIsNotCanonical(string text)
    {
        // Given: bytes that violate the one canonical exact-integer control representation.
        byte[] bytes = System.Text.Encoding.UTF8.GetBytes(text);
        // When: the native closed parser examines them.
        Exception? failure = Record.Exception(() => OrdinarySessionJson.Parse(bytes));
        // Then: no duplicate, whitespace alternative or out-of-domain integer is admitted.
        Assert.NotNull(failure);
    }

    /// <summary>A second RUN cannot evade the immutable cumulative admission allowance.</summary>
    /// <param name="verb">The protocol verb under test.</param>
    [Theory]
    [InlineData("train", Label = "training-overrun-before-finish")]
    [InlineData("forward", Label = "forward-overrun-before-finish")]
    public void ShouldRefuseTheNextCallbackWhenCumulativeWorkWouldExceedItsLimit(string verb)
    {
        // Given: one completed unit followed by an individually valid but cumulatively excessive RUN.
        using SessionControlFixture operation = new();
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
                work_count = 2,
            },
            new { kind = "finish", sequence = 3 }
        );
        using MemoryStream output = new();
        // When: the cumulative count would exceed the admitted two-unit prefix.
        Assert.Throws<ArgumentException>(() => SessionControlFixture.Serve(input, output, operation, verb));
        JsonElement[] frames = SessionControlFixture.Responses(output);
        // Then: the second callback never runs and only the first unit has a completion acknowledgment.
        Assert.Equal(1, operation.Completed);
        Assert.Equal(0, operation.Publications);
        Assert.Equal(2, frames.Length);
    }
}
