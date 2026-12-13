using System;
using System.IO;
using System.Numerics;
using Kamerton.Contracts.Semantics;
using Kamerton.Optimized.Engine;
using Kamerton.Optimized.Engine.Graph;
using Kamerton.Optimized.Kernels;
using Kamerton.Optimized.Tests.BFloat16Route;
using Kamerton.Optimized.Tests.Diagnostic;
using Kamerton.Optimized.Tests.Graph;
using Kamerton.TensorPack;
using Xunit;
using FloatTensor = Kamerton.Optimized.Kernels.FloatTensor<float>;

namespace Kamerton.Optimized.Tests.Kernels;

/// <summary>Verifies actual tensor storage survives the reopenable TensorPack boundary.</summary>
public sealed class FloatingTensorRecordSourceTests
{
    /// <summary>Verifies both storage dtypes stream correctly at partial-lane read boundaries.</summary>
    /// <param name="dtype">The tensor's actual storage type.</param>
    /// <param name="chunkSize">The caller's read buffer size.</param>
    /// <param name="expectedHex">The independent literal payload.</param>
    [Theory]
    [InlineData(ElementDType.Binary32, 1, "4523c17f00000080", Label = "fp32-byte-reads")]
    [InlineData(ElementDType.Binary32, 3, "4523c17f00000080", Label = "fp32-unaligned-reads")]
    [InlineData(ElementDType.Binary32, 16, "4523c17f00000080", Label = "fp32-oversized-read")]
    [InlineData(ElementDType.BFloat16, 1, "c17f0080", Label = "bf16-byte-reads")]
    [InlineData(ElementDType.BFloat16, 3, "c17f0080", Label = "bf16-unaligned-reads")]
    [InlineData(ElementDType.BFloat16, 16, "c17f0080", Label = "bf16-oversized-read")]
    public void ShouldPreserveStoredBytesWhenTensorPayloadIsReadInChunks(
        ElementDType dtype,
        int chunkSize,
        string expectedHex
    )
    {
        // Given: Immutable typed storage containing a NaN payload and negative zero.
        ITensorPackRecordSource source = CreateSource(dtype);
        using Stream stream = source.OpenPayloadSource();
        using MemoryStream collected = new();
        byte[] buffer = new byte[chunkSize];

        // When: A caller reads the stream using arbitrary buffer boundaries.
        int count;
        while ((count = stream.Read(buffer, 0, buffer.Length)) != 0)
        {
            collected.Write(buffer, 0, count);
        }

        // Then: Exact stored bytes, metadata and the stable end-of-stream agree.
        Assert.Equal(Convert.FromHexString(expectedHex), collected.ToArray());
        Assert.Equal(dtype, source.DType);
        Assert.Equal(new ulong[] { 1, 2 }, source.Dimensions.ToArray());
        Assert.Equal(source.PayloadByteCount, checked((ulong)stream.Position));
        Assert.Equal(stream.Length, stream.Position);
        Assert.Equal(0, stream.Read(buffer.AsSpan()));
    }

    /// <summary>Verifies each payload stream starts independently and closes independently.</summary>
    [Fact]
    public void ShouldRetainIndependentPositionWhenTensorPayloadIsReopened()
    {
        // Given: Two streams over the same immutable BF16 tensor.
        ITensorPackRecordSource source = CreateSource(ElementDType.BFloat16);
        using Stream first = source.OpenPayloadSource();
        using Stream second = source.OpenPayloadSource();

        // When: The first stream advances and closes without consuming the second.
        Assert.Equal(0xC1, first.ReadByte());
        first.Dispose();

        // Then: The second starts at zero while the disposed stream rejects further reads.
        Assert.Equal(0, second.Position);
        Assert.Equal(0xC1, second.ReadByte());
        Assert.False(first.CanRead);
        Assert.Throws<ObjectDisposedException>(() => first.ReadByte());
    }

    /// <summary>Verifies a real BF16 graph output enters TensorPack without an FP32 payload copy.</summary>
    [Fact]
    public void ShouldRetainBFloat16OutputBytesWhenActualGraphResultIsPublished()
    {
        // Given: The ordinary admitted BF16 graph and its independently evaluated output bytes.
        OptimizedGraphEngine<BFloat16> engine = OptimizedGraphTestContext.CreateGraphEngine<BFloat16>(
            BFloat16GraphTestContext.Configuration(),
            OptimizedGraphKnownAnswerData.ParameterValues
        );
        OptimizedGraphForwardResult<BFloat16> forward = engine.Forward(
            BFloat16GraphTestContext.Configuration().WorkloadConfiguration!,
            BFloat16GraphTestContext.View(OptimizedGraphKnownAnswerData.Input, 2, 2),
            "batch"
        );
        FloatingTensorRecordSource<BFloat16> source = new("prediction", forward.Output);
        using EngineStateMemoryStage stage = new();
        TensorPackResourceBudget budget = new(4096, 1, 8);

        // When: The existing staged codec publishes and authenticates the native tensor record.
        TensorPackWriteResult written = TensorPackCodec.WriteTensorPack(stage, [source], budget);
        TensorPackRecord record = Assert.Single(
            TensorPackCodec.ReadTensorPack(stage.PublishedBytes, written.Sha256, budget)
        );

        // Then: The record is exactly four BF16 stores, not four widened FP32 values.
        Assert.Equal("prediction", record.Name);
        Assert.Equal(ElementDType.BFloat16, record.DType);
        Assert.Equal(new ulong[] { 2, 2 }, record.Dimensions.ToArray());
        Assert.Equal(Convert.FromHexString("6d3f7abf0abf163f"), record.Payload.ToArray());
        Assert.Equal(8UL, source.PayloadByteCount);
    }

    private static ITensorPackRecordSource CreateSource(ElementDType dtype)
    {
        TensorShape shape = new([1, 2]);
        return dtype == ElementDType.BFloat16
            ? new FloatingTensorRecordSource<BFloat16>(
                "values",
                FloatTensor<BFloat16>.Create(
                    [BitConverter.UInt16BitsToBFloat16(0x7FC1), BitConverter.UInt16BitsToBFloat16(0x8000)],
                    shape
                )
            )
            : new FloatingTensorRecordSource<float>(
                "values",
                FloatTensor.Create(
                    [BitConverter.UInt32BitsToSingle(0x7FC12345), BitConverter.UInt32BitsToSingle(0x80000000)],
                    shape
                )
            );
    }
}
