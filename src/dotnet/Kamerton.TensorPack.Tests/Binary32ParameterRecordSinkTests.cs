using System;
using System.IO;
using Kamerton.Contracts.Semantics;
using Kamerton.TensorPack.Staging;
using Xunit;

namespace Kamerton.TensorPack.Tests;

/// <summary>Verifies staging lifecycle, canonical ordering, and guard refusals for binary32 parameter sinks.</summary>
public sealed class WhenBinary32ParameterRecordsAreStaged
{
    private static readonly byte[] TwoFloatWire = Convert.FromHexString("0000803f000000c0");

    private static readonly byte[] OneFloatWire = Convert.FromHexString("0000a040");

    /// <summary>Stages records in canonical name order, maps logical indices, clears buffers, and releases.</summary>
    [Fact]
    public void ShouldStageInCanonicalOrderCaptureClearAndReleaseWhenLifecycleSucceeds()
    {
        // Given: Two expected records whose logical indices (0=z.weight, 1=a.bias) reverse canonical name order
        Binary32ParameterRecordTestSink sink = CreateSwappedIndexSink();

        // When: Both records are opened in canonical order, written, committed, captured, cleared, and released
        (int Index, float[] Values)[] captured = StageCommitAndCaptureTwoRecords(sink);
        float[] weightSnapshot = [.. captured[0].Values];
        float[] biasSnapshot = [.. captured[1].Values];
        sink.Clear();
        sink.Release();

        // Then: Captured entries land at logical ParameterIndex slots and ClearStagedValues zeroes staged buffers
        Assert.Equal(2, captured.Length);
        Assert.Equal(0, captured[0].Index);
        Assert.Equal(1, captured[1].Index);
        Assert.Equal([5.0F], weightSnapshot);
        Assert.Equal([1.0F, -2.0F], biasSnapshot);
        Assert.Equal([0.0F], captured[0].Values);
        Assert.Equal([0.0F, 0.0F], captured[1].Values);
    }

    /// <summary>Leaves caller-owned arrays intact when Abort runs after candidate release.</summary>
    [Fact]
    public void ShouldPreserveReleasedValuesWhenAbortedAfterRelease()
    {
        // Given: A committed sink whose captured parameter buffers were released to the caller without clearing
        Binary32ParameterRecordTestSink sink = CreateSwappedIndexSink();
        (int Index, float[] Values)[] captured = StageCommitAndCaptureTwoRecords(sink);
        sink.Release();

        // When: Abort is called after candidate release
        sink.Abort();

        // Then: Released caller-owned parameter buffers retain their decoded values untouched
        Assert.Equal(0, captured[0].Index);
        Assert.Equal(1, captured[1].Index);
        Assert.Equal([5.0F], captured[0].Values);
        Assert.Equal([1.0F, -2.0F], captured[1].Values);
    }

    /// <summary>Rejects null constructor delegates before allocating staged state.</summary>
    [Fact]
    public void ShouldThrowArgumentNullExceptionWhenConstructorDelegateIsNull()
    {
        // Given: Valid fallback delegates paired individually with null delegates
        static Binary32ExpectedRecord GetRecord(int _) => new(0, "a.bias", new TensorShape([1UL]));
        static Exception CreateError(string message) => new TensorPackFormatException(message);

        // When: The sink constructor receives a null record callback or null error factory
        ArgumentNullException missingGetRecord = Assert.Throws<ArgumentNullException>(() =>
            new Binary32ParameterRecordTestSink(1, null!, CreateError)
        );
        ArgumentNullException missingCreateError = Assert.Throws<ArgumentNullException>(() =>
            new Binary32ParameterRecordTestSink(1, GetRecord, null!)
        );

        // Then: Each null argument is rejected by its exact parameter name
        Assert.Equal("getRecord", missingGetRecord.ParamName);
        Assert.Equal("createError", missingCreateError.ParamName);
    }

    /// <summary>Rejects descriptors that mismatch the next expected record in name, dtype, shape, or extent.</summary>
    /// <param name="name">The descriptor record name.</param>
    /// <param name="dtype">The descriptor element dtype.</param>
    /// <param name="dimensions">The descriptor dimensions.</param>
    /// <param name="elementCount">The descriptor element count.</param>
    /// <param name="payloadByteCount">The descriptor payload byte count.</param>
    [Theory]
    [InlineData("b.bias", ElementDType.Binary32, new ulong[] { 2UL }, 2UL, 8UL, Label = "wrong-name")]
    [InlineData("a.bias", ElementDType.Unsigned64, new ulong[] { 2UL }, 2UL, 8UL, Label = "wrong-dtype")]
    [InlineData("a.bias", ElementDType.Binary32, new ulong[] { 1UL, 2UL }, 2UL, 8UL, Label = "wrong-dimensions")]
    [InlineData("a.bias", ElementDType.Binary32, new ulong[] { 2UL }, 3UL, 8UL, Label = "wrong-element-count")]
    [InlineData("a.bias", ElementDType.Binary32, new ulong[] { 2UL }, 2UL, 4UL, Label = "wrong-payload-byte-count")]
    public void ShouldRejectMismatchedDescriptorWhenRecordIsOpened(
        string name,
        ElementDType dtype,
        ulong[] dimensions,
        ulong elementCount,
        ulong payloadByteCount
    )
    {
        // Given: A sink expecting a single rank-one binary32 parameter named a.bias
        Binary32ParameterRecordTestSink sink = CreateSink([new(0, "a.bias", new TensorShape([2UL]))]);
        TensorPackRecordDescriptor descriptor = new(name, dtype, dimensions, elementCount, payloadByteCount);

        // When: The mismatched descriptor is supplied to OpenRecord
        TensorPackFormatException error = Assert.Throws<TensorPackFormatException>(() => sink.OpenRecord(descriptor));

        // Then: The caller's error factory reports the structural descriptor mismatch
        Assert.Equal("Engine-state TensorPack has a wrong name, order, dtype, shape, or extent.", error.Message);
    }

    /// <summary>Rejects null descriptors, unexpected extra records, and writes after terminal state.</summary>
    [Fact]
    public void ShouldRejectInvalidOpenRecordCallsWhenNullExtraOrTerminal()
    {
        // Given: A single-record sink ready to receive its one expected record
        Binary32ParameterRecordTestSink sink = CreateSink([new(0, "a.bias", new TensorShape([1UL]))]);
        TensorPackRecordDescriptor valid = Descriptor("a.bias", [1UL], 1UL, 4UL);

        // When: Null, extra, and post-commit open calls are attempted
        ArgumentNullException nullDescriptor = Assert.Throws<ArgumentNullException>(() => sink.OpenRecord(null!));
        WriteRecord(sink, valid, OneFloatWire);
        TensorPackFormatException extraRecord = Assert.Throws<TensorPackFormatException>(() => sink.OpenRecord(valid));
        sink.Commit();
        InvalidOperationException afterCommit = Assert.Throws<InvalidOperationException>(() => sink.OpenRecord(valid));

        // Then: Each invalid state transition raises its exact exception type and message
        Assert.Equal("descriptor", nullDescriptor.ParamName);
        Assert.Equal("Engine-state TensorPack contains an unexpected extra parameter.", extraRecord.Message);
        Assert.Equal("Engine-state record sink is already terminal.", afterCommit.Message);
    }

    /// <summary>Rejects incomplete inventories and duplicate or post-abort commits.</summary>
    [Fact]
    public void ShouldRejectCommitWhenInventoryIsIncompleteOrSinkIsTerminal()
    {
        // Given: One sink missing its second record and one sink that commits and later aborts
        Binary32ParameterRecordTestSink incompleteSink = CreateSink([
            new(0, "a.bias", new TensorShape([1UL])),
            new(1, "z.weight", new TensorShape([1UL])),
        ]);
        WriteRecord(incompleteSink, Descriptor("a.bias", [1UL], 1UL, 4UL), OneFloatWire);

        Binary32ParameterRecordTestSink committedSink = CreateSink([new(0, "a.bias", new TensorShape([1UL]))]);
        WriteRecord(committedSink, Descriptor("a.bias", [1UL], 1UL, 4UL), OneFloatWire);
        committedSink.Commit();

        // When: Commit is attempted while incomplete, after commit, and after abort
        TensorPackFormatException incomplete = Assert.Throws<TensorPackFormatException>(incompleteSink.Commit);
        incompleteSink.Abort();
        InvalidOperationException openAfterAbort = Assert.Throws<InvalidOperationException>(() =>
            incompleteSink.OpenRecord(Descriptor("z.weight", [1UL], 1UL, 4UL))
        );
        InvalidOperationException commitAfterAbort = Assert.Throws<InvalidOperationException>(incompleteSink.Commit);
        InvalidOperationException doubleCommit = Assert.Throws<InvalidOperationException>(committedSink.Commit);

        // Then: Every invalid commit or post-abort open is refused with its exact diagnostic message
        Assert.Equal("Engine-state TensorPack parameter inventory is incomplete.", incomplete.Message);
        Assert.Equal("Engine-state record sink is already terminal.", openAfterAbort.Message);
        Assert.Equal("Engine-state record sink is already terminal.", commitAfterAbort.Message);
        Assert.Equal("Engine-state record sink is already terminal.", doubleCommit.Message);
    }

    /// <summary>Clears staged buffers on abort, keeps abort idempotent, and blocks later capture or release.</summary>
    [Fact]
    public void ShouldClearCapturedValuesAndBlockReleaseWhenAbortedBeforeRelease()
    {
        // Given: A committed single-record sink whose candidate entries were captured before release
        Binary32ParameterRecordTestSink sink = CreateSink([new(0, "a.bias", new TensorShape([2UL]))]);
        WriteRecord(sink, Descriptor("a.bias", [2UL], 2UL, 8UL), TwoFloatWire);
        sink.Commit();
        (int Index, float[] Values)[] captured = sink.Capture();

        // When: The unreleased candidate is aborted twice and lifecycle methods are retried
        sink.Abort();
        sink.Abort();
        InvalidOperationException clearAfterAbort = Assert.Throws<InvalidOperationException>(sink.Clear);
        InvalidOperationException releaseAfterAbort = Assert.Throws<InvalidOperationException>(sink.Release);
        InvalidOperationException captureAfterAbort = Assert.Throws<InvalidOperationException>(sink.Capture);

        // Then: Abort zeroed the staged buffer and permanently blocked further candidate operations
        Assert.Equal([0.0F, 0.0F], captured[0].Values);
        Assert.Equal("Engine-state candidate cannot be released.", clearAfterAbort.Message);
        Assert.Equal("Engine-state candidate cannot be released.", releaseAfterAbort.Message);
        Assert.Equal(
            "Engine-state records must authenticate exactly once before candidate creation.",
            captureAfterAbort.Message
        );
    }

    /// <summary>Enforces single-capture and pre-release ownership guards on candidate operations.</summary>
    [Fact]
    public void ShouldEnforceCandidateOwnershipGuardsWhenLifecycleTransitionsOccur()
    {
        // Given: A single-record sink stepping from uncommitted through captured to released
        Binary32ParameterRecordTestSink sink = CreateSink([new(0, "a.bias", new TensorShape([1UL]))]);

        // When: Candidate operations are invoked with a null delegate, before commit, twice, and after release
        ArgumentNullException nullFactory = Assert.Throws<ArgumentNullException>(() => sink.CaptureWith(null!));
        InvalidOperationException captureBeforeCommit = Assert.Throws<InvalidOperationException>(sink.Capture);
        InvalidOperationException clearBeforeCapture = Assert.Throws<InvalidOperationException>(sink.Clear);
        InvalidOperationException releaseBeforeCapture = Assert.Throws<InvalidOperationException>(sink.Release);

        WriteRecord(sink, Descriptor("a.bias", [1UL], 1UL, 4UL), OneFloatWire);
        sink.Commit();
        _ = sink.Capture();
        InvalidOperationException doubleCapture = Assert.Throws<InvalidOperationException>(sink.Capture);

        sink.Release();
        InvalidOperationException clearAfterRelease = Assert.Throws<InvalidOperationException>(sink.Clear);
        InvalidOperationException releaseAfterRelease = Assert.Throws<InvalidOperationException>(sink.Release);

        // Then: Every invalid candidate lifecycle call fails with its exact exception and message
        Assert.Equal("createEntry", nullFactory.ParamName);
        Assert.Equal(
            "Engine-state records must authenticate exactly once before candidate creation.",
            captureBeforeCommit.Message
        );
        Assert.Equal(
            "Engine-state records must authenticate exactly once before candidate creation.",
            doubleCapture.Message
        );
        Assert.Equal("Engine-state candidate cannot be released.", clearBeforeCapture.Message);
        Assert.Equal("Engine-state candidate cannot be released.", releaseBeforeCapture.Message);
        Assert.Equal("Engine-state candidate cannot be released.", clearAfterRelease.Message);
        Assert.Equal("Engine-state candidate cannot be released.", releaseAfterRelease.Message);
    }

    /// <summary>Enforces declared payload extent on the write stream returned for a staged record.</summary>
    [Fact]
    public void ShouldRejectPayloadExtentViolationsWhenRecordStreamIsWritten()
    {
        // Given: Two sinks opening a four-byte binary32 record stream
        Binary32ParameterRecordTestSink underwriteSink = CreateSink([new(0, "a.bias", new TensorShape([1UL]))]);
        Binary32ParameterRecordTestSink overflowSink = CreateSink([new(0, "a.bias", new TensorShape([1UL]))]);
        TensorPackRecordDescriptor descriptor = Descriptor("a.bias", [1UL], 1UL, 4UL);

        // When: One stream closes after two bytes and the other receives five bytes
        IOException underwrite = Assert.Throws<IOException>(() =>
        {
            using Stream stream = underwriteSink.OpenRecord(descriptor);
            stream.Write(OneFloatWire.AsSpan(0, 2));
        });
        IOException overflow = Assert.Throws<IOException>(() =>
        {
            using Stream stream = overflowSink.OpenRecord(descriptor);
            stream.Write(OneFloatWire);
            stream.WriteByte(0x00);
        });

        // Then: Both extent violations fail with the engine-state stream diagnostics
        Assert.Equal("Engine-state record ended before its declared payload extent.", underwrite.Message);
        Assert.Equal("Engine-state record exceeds its declared payload extent.", overflow.Message);
    }

    private static Binary32ParameterRecordTestSink CreateSwappedIndexSink()
    {
        return CreateSink([
            new(ParameterIndex: 0, CanonicalName: "z.weight", Shape: new TensorShape([1UL])),
            new(ParameterIndex: 1, CanonicalName: "a.bias", Shape: new TensorShape([2UL])),
        ]);
    }

    private static (int Index, float[] Values)[] StageCommitAndCaptureTwoRecords(Binary32ParameterRecordTestSink sink)
    {
        WriteRecord(sink, Descriptor("a.bias", [2UL], 2UL, 8UL), TwoFloatWire);
        WriteRecord(sink, Descriptor("z.weight", [1UL], 1UL, 4UL), OneFloatWire);
        sink.Commit();
        return sink.Capture();
    }

    private static Binary32ParameterRecordTestSink CreateSink(Binary32ExpectedRecord[] expected)
    {
        return new Binary32ParameterRecordTestSink(
            expected.Length,
            index => expected[index],
            static message => new TensorPackFormatException(message)
        );
    }

    private static TensorPackRecordDescriptor Descriptor(
        string name,
        ulong[] dimensions,
        ulong elementCount,
        ulong payloadByteCount
    )
    {
        return new TensorPackRecordDescriptor(name, ElementDType.Binary32, dimensions, elementCount, payloadByteCount);
    }

    private static void WriteRecord(
        Binary32ParameterRecordTestSink sink,
        TensorPackRecordDescriptor descriptor,
        ReadOnlySpan<byte> payload
    )
    {
        using Stream stream = sink.OpenRecord(descriptor);
        stream.Write(payload);
    }
}

internal sealed class Binary32ParameterRecordTestSink : Binary32ParameterRecordSink
{
    internal Binary32ParameterRecordTestSink(
        int recordCount,
        Func<int, Binary32ExpectedRecord> getRecord,
        Func<string, Exception> createError
    )
        : base(recordCount, getRecord, createError) { }

    internal (int Index, float[] Values)[] Capture()
    {
        return CaptureWith(static (index, values) => (index, values));
    }

    internal (int Index, float[] Values)[] CaptureWith(Func<int, float[], (int Index, float[] Values)> createEntry)
    {
        return CaptureCandidateEntries(createEntry);
    }

    internal void Clear()
    {
        ClearStagedValues();
    }

    internal void Release()
    {
        ReleaseStagedCandidate();
    }
}
