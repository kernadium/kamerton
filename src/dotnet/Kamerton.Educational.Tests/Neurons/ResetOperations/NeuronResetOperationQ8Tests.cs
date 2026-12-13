using System;
using System.Collections.Generic;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Educational.Optimizer.Q8;
using Kamerton.Educational.Runner.Optimizer;
using Kamerton.OptimizerSupport;
using Xunit;

namespace Kamerton.Educational.Tests.Neurons.ResetOperations;

/// <summary>Verifies atomic multi-slice reset over hybrid blockwise-q8 moment storage.</summary>
public sealed class WhenNeuronResetOperationBuildsHybridQ8Candidate
{
    /// <summary>Verifies each intersecting q8 block is encoded from the composite logical reset.</summary>
    [Fact]
    public void ShouldReencodeIntersectingBlocksAndPreserveOtherBytesWhenSlicesResetQ8Storage()
    {
        // Given: Two reset slices and an admitted off-encoder-image block they do not intersect
        NeuronCoordinate[] coordinates = [new NeuronCoordinate(0, 0), new NeuronCoordinate(0, 5)];
        NeuronResetOperationFixture fixture = NeuronResetOperationTestData.Create(
            OptimizerVariant.HybridBlockwiseAdamW8Bit,
            modelDim: 64,
            intermediateDim: 64,
            coordinates,
            seedOffEncoderImageQ8Block: true
        );
        int upIndex = NeuronResetOperationAssertions.FindIndex(
            fixture.Plan,
            GraphParameterRole.BlockUpProjectionWeight
        );
        AssertOffEncoderImageBlock(
            Assert.IsType<BlockwiseQ8MomentStorage>(fixture.State.Payload[upIndex].SecondMoment),
            blockNumber: 2
        );

        // When: Both slices are privately applied to parameters, moments, products, and ledger
        NeuronResetCandidate candidate = NeuronResetOperationTestData.Apply(fixture);

        // Then: Intersecting blocks use the composite encoding and every other byte is retained
        for (int parameterIndex = 0; parameterIndex < fixture.Plan.Count; parameterIndex++)
        {
            ParameterShapeDescriptor descriptor = fixture.Plan[parameterIndex];
            int[] resetIndices = NeuronResetOperationAssertions.ResetElementIndices(descriptor, coordinates);
            AssertHybridMoment(
                descriptor,
                OptimizerMomentKind.First,
                fixture.State.Payload[parameterIndex].FirstMoment,
                candidate.OptimizerState.Payload[parameterIndex].FirstMoment,
                resetIndices
            );
            AssertHybridMoment(
                descriptor,
                OptimizerMomentKind.Second,
                fixture.State.Payload[parameterIndex].SecondMoment,
                candidate.OptimizerState.Payload[parameterIndex].SecondMoment,
                resetIndices
            );
        }

        // And: The fixture distinguishes illegal per-slice q8 re-encoding from one composite pass
        int downIndex = NeuronResetOperationAssertions.FindIndex(
            fixture.Plan,
            GraphParameterRole.BlockDownProjectionWeight
        );
        AssertIllegalSequentialEncodingDiffers(
            fixture.Plan[downIndex],
            Assert.IsType<BlockwiseQ8MomentStorage>(fixture.State.Payload[downIndex].FirstMoment),
            coordinates
        );

        // And: Both selections, generations, products, and parameter generation bind together
        Assert.Equal(2, candidate.ResetEvent.SelectedSlices.Count);
        Assert.Equal(2, candidate.ResetEvent.SelectedSlices[0].NeuronResetGeneration);
        Assert.Equal(1, candidate.ResetEvent.SelectedSlices[1].NeuronResetGeneration);
        Assert.Equal(NeuronResetOperationTestData.UpdateCount, candidate.OptimizerState.CohortAges.UpdateCount);
        AssertResetProducts(candidate);

        OptimizerParameterSourceAdapter nextSource = Assert.IsType<OptimizerParameterSourceAdapter>(
            candidate.ParameterSource
        );
        Assert.NotEqual(
            fixture.Parameters.ParameterGenerationId.Value,
            nextSource.Registry.ParameterGenerationId.Value
        );
        NeuronResetOperationAssertions.AssertResetParameterInventory(
            fixture,
            nextSource.Registry,
            candidate.ResetEvent.SelectedSlices
        );
    }

    private static void AssertResetProducts(NeuronResetCandidate candidate)
    {
        HashSet<ulong> selected = [];
        foreach (NeuronResetEventSlice slice in candidate.ResetEvent.SelectedSlices)
        {
            selected.Add(slice.UpdateCohortOrdinal);
        }

        for (int index = 0; index < candidate.OptimizerState.CohortAges.FirstBetaProduct.Length; index++)
        {
            bool wasReset = selected.Contains(checked((ulong)index));
            Assert.Equal(wasReset ? 1.0F : 0.5F, candidate.OptimizerState.CohortAges.FirstBetaProduct[index]);
            Assert.Equal(wasReset ? 1.0F : 0.25F, candidate.OptimizerState.CohortAges.SecondBetaProduct[index]);
        }
    }

    private static void AssertHybridMoment(
        ParameterShapeDescriptor descriptor,
        OptimizerMomentKind momentKind,
        OptimizerMomentStorage priorStorage,
        OptimizerMomentStorage nextStorage,
        int[] resetIndices
    )
    {
        if (priorStorage is Binary32MomentStorage priorBinary32)
        {
            Binary32MomentStorage nextBinary32 = Assert.IsType<Binary32MomentStorage>(nextStorage);
            float[] expectedValues = priorBinary32.Values.ToArray();
            foreach (int resetIndex in resetIndices)
            {
                expectedValues[resetIndex] = 0.0F;
            }

            Assert.Equal(ValueBits(expectedValues), ValueBits(nextBinary32.Values));
            return;
        }

        BlockwiseQ8MomentStorage prior = Assert.IsType<BlockwiseQ8MomentStorage>(priorStorage);
        BlockwiseQ8MomentStorage next = Assert.IsType<BlockwiseQ8MomentStorage>(nextStorage);
        if (resetIndices.Length == 0)
        {
            AssertQ8StorageEqual(prior, next);
            return;
        }

        float[] composite = OptimizerQ8MomentTraversal.Decode<OptimizerQ8Binary32Arithmetic>(prior);
        foreach (int resetIndex in resetIndices)
        {
            composite[resetIndex] = 0.0F;
        }

        BlockwiseQ8MomentStorage canonical = OptimizerQ8MomentCodec.Encode(descriptor, momentKind, composite);
        byte[] expectedCodes = prior.Codes.ToArray();
        float[] expectedScales = prior.Scales.ToArray();
        int blockSize = checked((int)OptimizerParameterSemantics.BlockwiseQ8BlockSize);
        HashSet<int> intersectingBlocks = [];
        foreach (int resetIndex in resetIndices)
        {
            intersectingBlocks.Add(resetIndex / blockSize);
        }

        foreach (int blockNumber in intersectingBlocks)
        {
            int blockStart = checked(blockNumber * blockSize);
            int blockLength = Math.Min(blockSize, expectedCodes.Length - blockStart);
            canonical.Codes.Slice(blockStart, blockLength).CopyTo(expectedCodes.AsSpan(blockStart, blockLength));
            expectedScales[blockNumber] = canonical.Scales[blockNumber];
        }

        Assert.Equal(expectedCodes, next.Codes.ToArray());
        Assert.Equal(ValueBits(expectedScales), ScaleBits(next));
        float[] decoded = OptimizerQ8MomentTraversal.Decode<OptimizerQ8Binary32Arithmetic>(next);
        foreach (int resetIndex in resetIndices)
        {
            // OPT-STATE v2 has no unsigned zero entry: code 0 decodes to the
            // exact 0x336C3924 floor times this block's scale, not arithmetic zero.
            float expected = 0.0F;
            if (momentKind == OptimizerMomentKind.Second)
            {
                Assert.Equal((byte)0, next.Codes[resetIndex]);
                expected = BitConverter.UInt32BitsToSingle(0x336C_3924U) * next.Scales[resetIndex / blockSize];
            }
            Assert.Equal(BitConverter.SingleToInt32Bits(expected), BitConverter.SingleToInt32Bits(decoded[resetIndex]));
        }
    }

    private static void AssertQ8StorageEqual(BlockwiseQ8MomentStorage prior, BlockwiseQ8MomentStorage next)
    {
        Assert.Equal(prior.Codes.ToArray(), next.Codes.ToArray());
        Assert.Equal(ScaleBits(prior), ScaleBits(next));
    }

    private static void AssertIllegalSequentialEncodingDiffers(
        ParameterShapeDescriptor descriptor,
        BlockwiseQ8MomentStorage prior,
        IReadOnlyList<NeuronCoordinate> coordinates
    )
    {
        BlockwiseQ8MomentStorage sequential = prior;
        foreach (NeuronCoordinate coordinate in coordinates)
        {
            float[] logical = OptimizerQ8MomentTraversal.Decode<OptimizerQ8Binary32Arithmetic>(sequential);
            int[] sliceIndices = NeuronResetOperationAssertions.ResetElementIndices(descriptor, [coordinate]);
            foreach (int resetIndex in sliceIndices)
            {
                logical[resetIndex] = 0.0F;
            }

            sequential = OptimizerQ8MomentCodec.Encode(descriptor, OptimizerMomentKind.First, logical);
        }

        float[] compositeLogical = OptimizerQ8MomentTraversal.Decode<OptimizerQ8Binary32Arithmetic>(prior);
        foreach (int resetIndex in NeuronResetOperationAssertions.ResetElementIndices(descriptor, coordinates))
        {
            compositeLogical[resetIndex] = 0.0F;
        }

        BlockwiseQ8MomentStorage composite = OptimizerQ8MomentCodec.Encode(
            descriptor,
            OptimizerMomentKind.First,
            compositeLogical
        );
        bool sameCodes = sequential.Codes.SequenceEqual(composite.Codes);
        bool sameScales = ScaleBits(sequential).AsSpan().SequenceEqual(ScaleBits(composite));
        Assert.False(sameCodes && sameScales);
    }

    private static void AssertOffEncoderImageBlock(BlockwiseQ8MomentStorage storage, int blockNumber)
    {
        int blockSize = checked((int)OptimizerParameterSemantics.BlockwiseQ8BlockSize);
        int blockStart = checked(blockNumber * blockSize);
        int blockLength = Math.Min(blockSize, storage.Codes.Length - blockStart);
        float[] logical = new float[blockLength];
        byte[] reencoded = new byte[blockLength];
        OptimizerQ8MomentTraversal.DecodeBlock<OptimizerQ8Binary32Arithmetic>(storage, blockNumber, logical);
        float scale = OptimizerQ8MomentCodec.EncodeBlock(storage.MomentKind, logical, reencoded);
        bool sameCodes = storage.Codes.Slice(blockStart, blockLength).SequenceEqual(reencoded);
        bool sameScale =
            BitConverter.SingleToInt32Bits(storage.Scales[blockNumber]) == BitConverter.SingleToInt32Bits(scale);
        Assert.False(sameCodes && sameScale);
    }

    private static uint[] ScaleBits(BlockwiseQ8MomentStorage storage)
    {
        uint[] bits = new uint[storage.Scales.Length];
        for (int index = 0; index < bits.Length; index++)
        {
            bits[index] = unchecked((uint)BitConverter.SingleToInt32Bits(storage.Scales[index]));
        }

        return bits;
    }

    private static uint[] ValueBits(ReadOnlySpan<float> values)
    {
        uint[] bits = new uint[values.Length];
        for (int index = 0; index < bits.Length; index++)
        {
            bits[index] = unchecked((uint)BitConverter.SingleToInt32Bits(values[index]));
        }

        return bits;
    }
}
