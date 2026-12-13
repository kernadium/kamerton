using System;
using System.IO;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;
using Xunit;

namespace Kamerton.TestSupport.Execution;

/// <summary>
/// Ordinary initialization refuses invalid caller-owned outputs and never leaves a usable owner behind. Written once;
/// each engine's subclass supplies its own initialization call and output declarations.
/// </summary>
public abstract class InitializationBoundarySuite
{
    /// <summary>The declaration of the initial parameters output.</summary>
    internal abstract OutputDeclaration ParameterOutput { get; }

    /// <summary>The declaration of the initial optimizer state output.</summary>
    internal abstract OutputDeclaration StateOutput { get; }

    /// <summary>
    /// Runs ordinary training initialization of the engine on its standard model and optimizer, returning the
    /// initialization record of the new owner.
    /// </summary>
    internal abstract InitializationRecord InitializeTraining(
        OutputDeclaration parameterOutput,
        Stream parameterDestination,
        OutputDeclaration stateOutput,
        Stream stateDestination
    );

    /// <summary>
    /// Fresh whole-artifact nonseekable outputs retain literal POSIX backslashes and remain caller-owned.
    /// </summary>
    [Fact]
    public void ShouldPublishExactRecordsWhenFreshNonseekableDestinationsAreUsed()
    {
        // Given: Two distinct writable sinks with no seek/length capability and literal backslashes in their declared
        // paths.
        using NonseekableSink parameters = new();
        using NonseekableSink state = new();
        OutputDeclaration parameterOutput = ParameterOutput with { Path = @"literal\parameters.tensorpack" };
        OutputDeclaration stateOutput = StateOutput with { Path = @"literal\state.tensorpack" };

        // When: Ordinary initialization writes complete actual TensorPacks before exposing its training owner.
        InitializationRecord record = InitializeTraining(parameterOutput, parameters, stateOutput, state);

        // Then: The immutable record authenticates exactly those bytes/paths and neither caller stream is closed.
        Assert.Equal(parameterOutput.Path, record.ParameterTensorPack.Path);
        Assert.Equal(stateOutput.Path, record.InitialStateTensorPackOrNull!.Path);
        Assert.Equal(InitializationRecordCodec.ComputeSha256(parameters.ToArray()), record.ParameterTensorPack.Sha256);
        Assert.Equal(
            InitializationRecordCodec.ComputeSha256(state.ToArray()),
            record.InitialStateTensorPackOrNull.Sha256
        );
        Assert.True(parameters.CanWrite);
        Assert.True(state.CanWrite);
    }

    /// <summary>
    /// Output aliases and nonfresh destinations fail admission before an owner or output bytes escape.
    /// </summary>
    [Theory]
    [InlineData("path", Label = "duplicate-declared-path")]
    [InlineData("stream", Label = "same-stream-instance")]
    [InlineData("readonly", Label = "nonwritable")]
    [InlineData("length", Label = "nonempty-at-zero")]
    [InlineData("position", Label = "empty-at-nonzero")]
    public void ShouldRefuseBeforePublicationWhenOutputDestinationsAreInvalid(string defect)
    {
        // Given: One invalid destination attribute under a valid model, optimizer and authenticated seed.
        using MemoryStream parameters = defect == "readonly" ? new([], writable: false) : new();
        using MemoryStream state = new();
        if (defect == "length")
        {
            parameters.WriteByte(1);
            parameters.Position = 0;
        }
        else if (defect == "position")
        {
            parameters.Position = 1;
        }
        byte[] before = parameters.ToArray();
        InitializationRecord? published = null;

        // When: The public factory validates both declarations and both caller streams.
        ArgumentException error = Assert.Throws<ArgumentException>(() =>
            published = InitializeTraining(
                ParameterOutput,
                parameters,
                defect == "path" ? StateOutput with { Path = ParameterOutput.Path } : StateOutput,
                defect == "stream" ? parameters : state
            )
        );

        // Then: Existing bytes survive, the second sink stays empty, and no owner is returned.
        Assert.Null(published);
        Assert.Equal(before, parameters.ToArray());
        Assert.Empty(state.ToArray());
        if (defect is "readonly" or "length" or "position")
        {
            Assert.Equal("parameterDestination", error.ParamName);
            Assert.StartsWith(
                "Initialization output destination must be writable; "
                    + "a seekable sink must be empty and positioned at zero.",
                error.Message,
                StringComparison.Ordinal
            );
        }
    }

    /// <summary>I/O failures may leave caller-owned partial bytes but must never return a usable owner.</summary>
    [Theory]
    [InlineData(false, Label = "second-output-write")]
    [InlineData(true, Label = "second-output-flush")]
    public void ShouldReturnNoOwnerWhenAnOutputWriteOrFlushFails(bool failFlush)
    {
        // Given: An ordinary first destination and a second sink that fails during write or flush.
        using MemoryStream parameters = new();
        using FailingSink state = new(failFlush);
        InitializationRecord? published = null;

        // When: Initialization reaches the failing caller-owned output.
        Assert.Throws<IOException>(() =>
            published = InitializeTraining(ParameterOutput, parameters, StateOutput, state)
        );

        // Then: No owner escapes; written bytes remain caller-owned and both sinks remain open.
        Assert.Null(published);
        Assert.NotEmpty(parameters.ToArray());
        Assert.NotEmpty(state.ToArray());
        Assert.True(parameters.CanWrite);
        Assert.True(state.CanWrite);
    }
}

/// <summary>A writable caller-owned sink that cannot seek and reports no length.</summary>
internal sealed class NonseekableSink : Stream
{
    private readonly MemoryStream storage = new();
    public override bool CanRead => false;
    public override bool CanWrite => storage.CanWrite;
    public override bool CanSeek => false;
    public override long Length => throw new NotSupportedException();
    public override long Position
    {
        get => throw new NotSupportedException();
        set => throw new NotSupportedException();
    }

    internal byte[] ToArray()
    {
        return storage.ToArray();
    }

    public override void Write(byte[] buffer, int offset, int count)
    {
        storage.Write(buffer, offset, count);
    }

    public override void Flush()
    {
        storage.Flush();
    }

    public override int Read(byte[] buffer, int offset, int count)
    {
        throw new NotSupportedException();
    }

    public override long Seek(long offset, SeekOrigin origin)
    {
        throw new NotSupportedException();
    }

    public override void SetLength(long value)
    {
        throw new NotSupportedException();
    }

    protected override void Dispose(bool disposing)
    {
        if (disposing)
        {
            storage.Dispose();
        }
        base.Dispose(disposing);
    }
}

/// <summary>A memory sink that keeps what was written and then fails the write (one byte kept) or the flush.</summary>
internal sealed class FailingSink(bool failFlush) : MemoryStream
{
    public override void Write(byte[] buffer, int offset, int count)
    {
        Write(buffer.AsSpan(offset, count));
    }

    public override void Write(ReadOnlySpan<byte> buffer)
    {
        byte[] written = (failFlush ? buffer : buffer[..1]).ToArray();
        base.Write(written, 0, written.Length);
        if (!failFlush)
        {
            throw new IOException("Injected caller output write failure.");
        }
    }

    public override void Flush()
    {
        throw new IOException("Injected caller output flush failure.");
    }
}
