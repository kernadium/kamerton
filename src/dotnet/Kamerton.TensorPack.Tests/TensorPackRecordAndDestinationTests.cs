using System;
using System.IO;
using Kamerton.Contracts.Semantics;
using Kamerton.TensorPack.Writing;
using Xunit;

namespace Kamerton.TensorPack.Tests;

/// <summary>Verifies TensorPack record guards, value equality, source views, and destination checks.</summary>
public sealed class WhenTensorPackRecordsAndDestinationsAreValidated
{
    private static readonly byte[] FourBytePayload = Convert.FromHexString("0000803f");

    private static readonly byte[] SixteenBytePayload = Convert.FromHexString("0000803f000000400000404000008040");

    /// <summary>Rejects ranks beyond the frozen v1 maximum and zero-valued dimensions.</summary>
    [Fact]
    public void ShouldRejectRankOverflowAndZeroDimensionWhenRecordIsConstructed()
    {
        // Given: A nine-dimensional shape exceeding MaximumRank and a rank-two shape with a zero axis
        ulong[] rankTooHigh = [1UL, 1UL, 1UL, 1UL, 1UL, 1UL, 1UL, 1UL, 1UL];
        ulong[] zeroAxis = [2UL, 0UL];

        // When: TensorPackRecord validates both shapes
        TensorPackConfigurationException rankError = Assert.Throws<TensorPackConfigurationException>(() =>
            new TensorPackRecord("a", ElementDType.Unsigned8, rankTooHigh, [0x01])
        );
        TensorPackConfigurationException zeroError = Assert.Throws<TensorPackConfigurationException>(() =>
            new TensorPackRecord("a", ElementDType.Unsigned8, zeroAxis, [])
        );

        // Then: Both structural violations fail with their exact contract messages
        Assert.Equal("Tensor rank exceeds the v1 maximum.", rankError.Message);
        Assert.Equal("Every non-scalar tensor dimension must be nonzero.", zeroError.Message);
    }

    /// <summary>Rejects u64 element-count and payload-byte overflows as well as byte-length mismatches.</summary>
    [Fact]
    public void ShouldRejectCountOverflowsAndPayloadLengthMismatchWhenRecordIsConstructed()
    {
        // Given: Dimensions overflowing element count, dimensions overflowing byte count, and a truncated payload
        ulong[] elementOverflowShape = [ulong.MaxValue, 2UL];
        ulong[] byteOverflowShape = [(ulong.MaxValue / sizeof(float)) + 1UL];

        // When: TensorPackRecord validates each invalid geometry or payload extent
        TensorPackConfigurationException elementOverflow = Assert.Throws<TensorPackConfigurationException>(() =>
            new TensorPackRecord("a", ElementDType.Unsigned8, elementOverflowShape, [])
        );
        TensorPackConfigurationException byteOverflow = Assert.Throws<TensorPackConfigurationException>(() =>
            new TensorPackRecord("a", ElementDType.Binary32, byteOverflowShape, [])
        );
        TensorPackConfigurationException lengthMismatch = Assert.Throws<TensorPackConfigurationException>(() =>
            new TensorPackRecord("a", ElementDType.Binary32, [2UL], FourBytePayload)
        );

        // Then: Overflow errors wrap OverflowException and mismatches fail with exact diagnostic messages
        Assert.Equal("Tensor shape element count overflows u64.", elementOverflow.Message);
        Assert.IsType<OverflowException>(elementOverflow.InnerException);
        Assert.Equal("Tensor payload byte count overflows u64.", byteOverflow.Message);
        Assert.IsType<OverflowException>(byteOverflow.InnerException);
        Assert.Equal("Tensor payload byte count does not match shape and dtype.", lengthMismatch.Message);
    }

    /// <summary>Implements structural value equality, hash consistency, operators, and read-only access.</summary>
    [Fact]
    public void ShouldCompareRecordsByValueAndExposeSourceViewWhenInspected()
    {
        // Given: Equal records, individually mutated records, and a null reference
        TensorPackRecord baseline = new("layer.weight", ElementDType.Binary32, [2UL, 2UL], SixteenBytePayload);
        TensorPackRecord equalCopy = new("layer.weight", ElementDType.Binary32, [2UL, 2UL], SixteenBytePayload);
        TensorPackRecord differentName = new("layer.bias", ElementDType.Binary32, [2UL, 2UL], SixteenBytePayload);
        TensorPackRecord differentDType = new("layer.weight", ElementDType.Unsigned8, [16UL], SixteenBytePayload);
        TensorPackRecord differentShape = new("layer.weight", ElementDType.Binary32, [4UL], SixteenBytePayload);
        byte[] alteredBytes = [.. SixteenBytePayload];
        alteredBytes[^1] ^= 0xFF;
        TensorPackRecord differentPayload = new("layer.weight", ElementDType.Binary32, [2UL, 2UL], alteredBytes);
        TensorPackRecord? absent = null;
        ITensorPackRecordSource source = baseline;

        // When: Equality, hashing, operators, and explicit ITensorPackRecordSource members are exercised
        byte[] streamedPayload = new byte[checked((int)source.PayloadByteCount)];
        bool sourceWritable;
        using (Stream payloadStream = source.OpenPayloadSource())
        {
            sourceWritable = payloadStream.CanWrite;
            payloadStream.ReadExactly(streamedPayload);
        }

        // Then: Equality matches all fields, operators handle null symmetrically, and source view matches payload
        Assert.True(baseline.Equals(equalCopy));
        Assert.True(baseline.Equals((object)equalCopy));
        Assert.Equal(baseline.GetHashCode(), equalCopy.GetHashCode());
        Assert.True(baseline == equalCopy);
        Assert.False(baseline != equalCopy);
        Assert.False(baseline.Equals(absent));
        Assert.False(baseline.Equals((object?)null));
        Assert.False(baseline.Equals("layer.weight"));
        Assert.True(absent == null);
        Assert.False(absent == baseline);
        Assert.False(baseline == absent);
        Assert.True(baseline != absent);
        Assert.False(baseline.Equals(differentName));
        Assert.False(baseline.Equals(differentDType));
        Assert.False(baseline.Equals(differentShape));
        Assert.False(baseline.Equals(differentPayload));
        Assert.True(baseline != differentPayload);
        Assert.Equal("layer.weight", source.Name);
        Assert.Equal(ElementDType.Binary32, source.DType);
        Assert.Equal([2UL, 2UL], source.Dimensions.ToArray());
        Assert.Equal((ulong)SixteenBytePayload.Length, source.PayloadByteCount);
        Assert.False(sourceWritable);
        Assert.Equal(SixteenBytePayload, streamedPayload);
    }

    /// <summary>Validates staged destinations for null, writability, emptiness, and non-seekable streams.</summary>
    [Fact]
    public void ShouldValidateStagedDestinationsWhenStreamsAreChecked()
    {
        // Given: Invalid null/read-only/non-empty/positioned streams and valid empty seekable and non-seekable streams
        using MemoryStream readOnlyStream = new(FourBytePayload, writable: false);
        using MemoryStream nonEmptyAtStart = new();
        nonEmptyAtStart.Write(FourBytePayload);
        nonEmptyAtStart.Position = 0;
        using MemoryStream positionedAwayFromStart = new();
        positionedAwayFromStart.Position = 4;
        using MemoryStream emptySeekable = new();
        using NonSeekableWritableStream nonSeekableWritable = new();

        // When: TensorPackPayloadDestination.Validate evaluates each destination stream
        ArgumentNullException nullError = Assert.Throws<ArgumentNullException>(() =>
            TensorPackPayloadDestination.Validate(null!)
        );
        TensorPackConfigurationException readOnlyError = Assert.Throws<TensorPackConfigurationException>(() =>
            TensorPackPayloadDestination.Validate(readOnlyStream)
        );
        TensorPackConfigurationException nonEmptyError = Assert.Throws<TensorPackConfigurationException>(() =>
            TensorPackPayloadDestination.Validate(nonEmptyAtStart)
        );
        TensorPackConfigurationException positionError = Assert.Throws<TensorPackConfigurationException>(() =>
            TensorPackPayloadDestination.Validate(positionedAwayFromStart)
        );
        Exception? emptySeekableError = Record.Exception(() => TensorPackPayloadDestination.Validate(emptySeekable));
        Exception? nonSeekableError = Record.Exception(() =>
            TensorPackPayloadDestination.Validate(nonSeekableWritable)
        );

        // Then: Invalid destinations fail with exact messages and valid empty or non-seekable writable streams pass
        Assert.Equal("destination", nullError.ParamName);
        Assert.Equal("TensorPack staged record destination must be writable.", readOnlyError.Message);
        Assert.Equal(
            "TensorPack staged record destination must be empty and positioned at its beginning.",
            nonEmptyError.Message
        );
        Assert.Equal(
            "TensorPack staged record destination must be empty and positioned at its beginning.",
            positionError.Message
        );
        Assert.Null(emptySeekableError);
        Assert.Null(nonSeekableError);
    }

    private sealed class NonSeekableWritableStream : Stream
    {
        public override bool CanRead => false;

        public override bool CanSeek => false;

        public override bool CanWrite => true;

        public override long Length => throw new NotSupportedException();

        public override long Position
        {
            get => throw new NotSupportedException();
            set => throw new NotSupportedException();
        }

        public override void Flush() { }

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

        public override void Write(byte[] buffer, int offset, int count) { }
    }
}
