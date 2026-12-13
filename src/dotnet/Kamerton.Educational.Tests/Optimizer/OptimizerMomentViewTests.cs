using System;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.Optimizer.AdamW;
using Kamerton.Educational.Optimizer.Moments;
using Kamerton.Educational.Optimizer.Q8;
using Kamerton.Educational.Tests.Optimizer.Q8;
using Kamerton.OptimizerSupport;
using Xunit;

namespace Kamerton.Educational.Tests.Optimizer;

/// <summary>
/// Checks logical q8 reads and the closed AdamW representation choice without changing optimizer state.
/// </summary>
public sealed class WhenOptimizerMemoryIsInspected
{
    /// <summary>Compares a strided view across physical block boundaries with the existing full decoder.</summary>
    [Theory]
    [InlineData(false, Label = "first-moment-decoded-view")]
    [InlineData(true, Label = "second-moment-decoded-view")]
    public void ShouldReadExactLogicalValuesAndPhysicalMetadataWhenQuantizedMomentsAreViewed(bool second)
    {
        // Given: Two tensor-local blocks with different scales and immutable authenticated codes.
        ParameterShapeDescriptor descriptor = OptimizerQ8MomentCodecTestContext.Descriptor(513);
        float[] logical = new float[513];
        for (int index = 0; index < logical.Length; index++)
        {
            logical[index] = (index + 1) * (second ? 0.25F : -0.5F);
        }

        BlockwiseQ8MomentStorage storage = OptimizerQ8MomentCodec.Encode(
            descriptor,
            second ? OptimizerMomentKind.Second : OptimizerMomentKind.First,
            logical
        );
        byte[] codes = storage.Codes.ToArray();
        float[] scales = storage.Scales.ToArray();
        float[] expected = OptimizerQ8MomentTraversal.Decode<OptimizerQ8Binary32Arithmetic>(storage);

        // When: A read-only logical slice crosses each block boundary without materializing the tensor.
        OptimizerMomentView view = new(storage, offset: 0, stride: 128, count: 5);
        for (int index = 0; index < view.Count; index++)
        {
            QuantizedMomentValue element = Assert.IsType<QuantizedMomentValue>(view[index]);
            int physicalIndex = index * 128;
            Assert.Equal(
                BitConverter.SingleToInt32Bits(expected[physicalIndex]),
                BitConverter.SingleToInt32Bits(element.Value)
            );
            Assert.Equal(physicalIndex / 256, element.BlockNumber);
            Assert.Equal(scales[physicalIndex / 256], element.Scale);
            Assert.Equal(codes[physicalIndex], element.Code);
        }

        // Then: Bounds refuse, and every original code and scale remains unchanged.
        Assert.Throws<ArgumentOutOfRangeException>(() => view[-1]);
        Assert.Throws<ArgumentOutOfRangeException>(() => view[5]);
        Assert.Equal(codes, storage.Codes.ToArray());
        Assert.Equal(scales, storage.Scales.ToArray());
    }

    /// <summary>Pins the existing 4096-element eligibility boundary for both admitted variants.</summary>
    [Theory]
    [InlineData(4095, false, Label = "hybrid-small-matrix-fallback")]
    [InlineData(4096, true, Label = "hybrid-threshold-matrix-q8")]
    public void ShouldChooseTheOriginalMomentRepresentationWhenTheClosedAdamWFamilyIsSelected(int count, bool quantized)
    {
        // Given: A matrix immediately below or at the contract's eligibility boundary.
        ParameterShapeDescriptor descriptor = OptimizerQ8MomentCodecTestContext.Descriptor(count);

        // When: Both closed optimizer objects decide their retained memory representation.
        OptimizerMomentStorageKind full = AdamWVariant.From(OptimizerVariant.AdamW32).MomentStorageFor(descriptor);
        OptimizerMomentStorageKind hybrid = AdamWVariant
            .From(OptimizerVariant.HybridBlockwiseAdamW8Bit)
            .MomentStorageFor(descriptor);

        // Then: AdamW32 remains FP32 and hybrid changes only this eligible matrix's moment representation.
        Assert.Equal(OptimizerMomentStorageKind.Binary32, full);
        Assert.Equal(quantized ? OptimizerMomentStorageKind.BlockwiseQ8 : OptimizerMomentStorageKind.Binary32, hybrid);
    }
}
