using System;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Engine;
using Kamerton.Optimized.Engine.Parameter;
using Kamerton.Optimized.Optimizer;
using Kamerton.Optimized.Optimizer.Cohort;
using Kamerton.Optimized.Optimizer.Q8;
using Kamerton.Optimized.Runner.Optimizer;
using Kamerton.Optimized.Tests.Kernels;
using Kamerton.Optimized.Tests.TrainingState;
using Kamerton.OptimizerSupport;
using Xunit;
using static Kamerton.Optimized.Tests.Optimizer.OptimizerFacadeTestContext;
using OptimizedTrainingSnapshot = Kamerton.Optimized.Runner.Training.OptimizedTrainingSnapshot<float>;
using OptimizedTrainingState = Kamerton.Optimized.Runner.Training.OptimizedTrainingState<float>;

namespace Kamerton.Optimized.Tests.Optimizer;

/// <summary>
/// Verifies the q8 top-16 prefix lookup table across every finite binary32 prefix bucket, vectorized
/// second-moment validation across Vector512/tail widths, and overlapped fingerprinting and transaction identity.
/// </summary>
public sealed class OptimizedQ8PrefixLookupAndPipelineTests
{
    private const int PositiveUnitPrefix = 0x3F80;
    private const int NegativeZeroPrefix = 0x8000;
    private const int NegativeUnitPrefix = 0xBF80;
    private const uint LowBitsMask = 0xFFFFU;

    /// <summary>Verifies every unit-interval binary32 prefix bucket matches exact distance search.</summary>
    /// <param name="firstMoment">Whether the signed first-moment codebook is verified.</param>
    [Theory]
    [InlineData(true, Label = "signed-first-moment")]
    [InlineData(false, Label = "unsigned-second-moment")]
    public void ShouldMatchExactDistanceSearchWhenProbingEveryUnitPrefixBucket(bool firstMoment)
    {
        // Given: The authenticated q8 codebook and its precomputed top-16 prefix lookup table.
        OptimizerMomentKind momentKind = firstMoment ? OptimizerMomentKind.First : OptimizerMomentKind.Second;
        ReadOnlySpan<float> codebook = OptimizerQ8MomentTraversal.Codebook(momentKind);
        Q8MomentLookupTable lookup = Q8MomentLookupTable.For(momentKind);

        // When: Both endpoints of all 32,512 interior prefix buckets plus extrema and nonfinite sentinels are checked.
        int mismatches = CountBucketEndpointMismatches(momentKind, codebook, lookup);
        float[] boundarySentinels = [-2.0F, -1.0F, -0.0F, 0.0F, 1.0F, 2.0F];
        foreach (float sentinel in boundarySentinels)
        {
            byte observed = OptimizerQ8MomentCodec.FindNearestCode(sentinel, momentKind);
            byte expected = OptimizedSimdOptimizerTests.ReferenceFindNearestCode(sentinel, codebook);
            if (observed != expected)
            {
                mismatches++;
            }
        }

        // Then: Every bucket endpoint, midpoint neighbor, sentinel, and nonfinite input agrees exactly.
        Assert.Equal(0, mismatches);
        Assert.Equal((byte)0, OptimizerQ8MomentCodec.FindNearestCode(float.NegativeInfinity, momentKind));
        Assert.Equal(
            OptimizerQ8Codebooks.UnitEndpointCode,
            OptimizerQ8MomentCodec.FindNearestCode(float.PositiveInfinity, momentKind)
        );
        Assert.Equal((byte)0, OptimizerQ8MomentCodec.FindNearestCode(float.NaN, momentKind));
    }

    /// <summary>Verifies vectorized block validation preserves exact element order across Vector512 widths.</summary>
    /// <param name="length">The block length spanning exact Vector512 multiples and tails.</param>
    [Theory]
    [InlineData(16, Label = "vector512-exact")]
    [InlineData(17, Label = "vector512-tail-1")]
    [InlineData(32, Label = "vector512-double")]
    [InlineData(256, Label = "full-q8-block")]
    public void ShouldPreserveElementOrderWhenVector512SecondMomentValidationFails(int length)
    {
        // Given: A second-moment block with a negative element ahead of a trailing NaN.
        float[] values = new float[length];
        values[length - 2] = -0.125F;
        values[length - 1] = float.NaN;
        byte[] codes = new byte[length];
        Array.Fill(codes, (byte)0xA5);

        // When: The q8 block encoder validates the block.
        OptimizerException error = Assert.Throws<OptimizerException>(() =>
            OptimizerQ8MomentCodec.EncodeBlock(OptimizerMomentKind.Second, values, codes)
        );

        // Then: The earlier negative element refusal wins and no destination byte is written.
        Assert.Contains("nonnegative", error.Message, StringComparison.Ordinal);
        Assert.All(codes, code => Assert.Equal((byte)0xA5, code));
    }

    /// <summary>Verifies pipelined parameter fingerprinting matches sequential hashing and disposes cleanly.</summary>
    /// <param name="fullTensorWrites">Whether each tensor is written in one full-extent call or chunked.</param>
    [Theory]
    [InlineData(true, Label = "full-tensor-uninitialized-write")]
    [InlineData(false, Label = "chunked-partial-writes")]
    public void ShouldMatchSequentialFingerprintWhenParameterUpdatePipelinesHashing(bool fullTensorWrites)
    {
        // Given: A live hybrid parameter registry and patterned finite replacements.
        ConfigurationRecord configuration = OptimizedKernelTestContext.CreateTrainingConfiguration(
            HybridModel(),
            HybridOptimizer()
        );
        OptimizedParameterRegistry source = OptimizedTrainingStateFixture
            .CreateState(configuration, allOnes: true)
            .Snapshot.Parameters;
        float[][] replacements = BuildPatternedReplacements(source);

        // When: The replacement builder pipelines per-tensor SHA-256 while writing and completes cleanly.
        OptimizedParameterRegistry pipelined;
        using (OptimizedParameterUpdate update = new(source, () => "tx-identity-match"))
        {
            WriteAllParameters(update, replacements, fullTensorWrites);
            Assert.Throws<ArgumentException>(() => update.Complete(source.ParameterGenerationId));
            pipelined = update.Complete();
        }

        // Then: Fingerprint and generation identity match sequential CreateUpdated bit-for-bit.
        OptimizedParameterEntry[] entries = new OptimizedParameterEntry[source.Count];
        for (int index = 0; index < source.Count; index++)
        {
            entries[index] = pipelined[index];
        }

        OptimizedParameterRegistry sequential = OptimizedParameterRegistry.CreateUpdated(
            source,
            entries,
            transactionIdentity: "tx-identity-match"
        );
        Assert.Equal(sequential.Fingerprint, pipelined.Fingerprint);
        Assert.Equal(sequential.ParameterGenerationId, pipelined.ParameterGenerationId);
    }

    /// <summary>Verifies disposing an abandoned partial update joins pending hashing and refuses further use.</summary>
    [Fact]
    public void ShouldJoinPendingHashingAndRefuseReuseWhenPartialUpdateIsDisposed()
    {
        // Given: A parameter update with its first tensor completed and its remaining tensors unwritten.
        ConfigurationRecord configuration = OptimizedKernelTestContext.CreateTrainingConfiguration(
            HybridModel(),
            HybridOptimizer()
        );
        OptimizedParameterRegistry source = OptimizedTrainingStateFixture
            .CreateState(configuration, allOnes: true)
            .Snapshot.Parameters;
        float[][] replacements = BuildPatternedReplacements(source);
        OptimizedParameterUpdate update = new(source, "abandoned-tx");
        update.Write(0, 0UL, replacements[0]);

        // When: The abandoned update is disposed without completing.
        update.Dispose();
        update.Dispose();

        // Then: Subsequent writes and completion refuse with ObjectDisposedException.
        Assert.Throws<ObjectDisposedException>(() => update.Write(1, 0UL, replacements[1]));
        Assert.Throws<ObjectDisposedException>(() => update.Complete());
    }

    /// <summary>Verifies overlapped transaction identity matches sequential derivation and error precedence.</summary>
    [Fact]
    public void ShouldPreserveIdentityAndRefusalPrecedenceWhenTransactionIdentityOverlaps()
    {
        // Given: A hybrid training state, valid gradients, and one mismatched freeze layout.
        ConfigurationRecord configuration = OptimizedKernelTestContext.CreateTrainingConfiguration(
            HybridModel(),
            HybridOptimizer()
        );
        OptimizedTrainingState training = OptimizedTrainingStateFixture.CreateState(configuration, allOnes: true);
        OptimizedTrainingSnapshot before = training.Snapshot;
        OptimizedGradientRegistry gradients = OptimizedTrainingStateFixture.Gradients(before.Parameters);
        FreezeSelection active = OptimizedTrainingStateFixture.Active(configuration);
        ParameterShapePlan plan = ParameterShapePlan.Create(configuration.ModelConfiguration);
        string configurationSha256 = ConfigurationCodec.ComputeSha256(ConfigurationCodec.Serialize(configuration));
        string expectedTxIdentity = OptimizerTransactionIdentity.Apply(
            configurationSha256,
            plan,
            before,
            gradients,
            active
        );
        OptimizerCohortLayout mismatchedLayout = OptimizerCohortLayout.Create(ParameterShapePlan.Create(Model()));
        FreezeSelection invalidFreeze = FreezeSelection.Create(mismatchedLayout, []);

        // When: An invalid freeze selection fails first, then the valid update runs with overlapped identity.
        Assert.Throws<OptimizerException>(() => training.ApplyOptimizer(gradients, invalidFreeze));
        Assert.Same(before, training.Snapshot);
        OptimizedTrainingSnapshot after = training.ApplyOptimizer(gradients, active);

        // Then: The adopted generation matches the sequential transaction identity derivation exactly.
        ParameterGenerationId expectedGeneration = ParameterTransactionGeneration.Derive(
            OptimizedParameterRegistry.TransactionDomain,
            before.Parameters.ParameterGenerationId,
            after.Parameters.Fingerprint,
            expectedTxIdentity
        );
        Assert.Equal(expectedGeneration, after.Parameters.ParameterGenerationId);
    }

    private static int CountBucketEndpointMismatches(
        OptimizerMomentKind momentKind,
        ReadOnlySpan<float> codebook,
        Q8MomentLookupTable lookup
    )
    {
        int mismatches = 0;
        for (int prefix = 0; prefix < PositiveUnitPrefix; prefix++)
        {
            uint raw = (uint)prefix << 16;
            mismatches += CheckBucketEndpoints(
                momentKind,
                codebook,
                lookup,
                prefix,
                BitConverter.UInt32BitsToSingle(raw),
                BitConverter.UInt32BitsToSingle(raw | LowBitsMask)
            );
        }

        for (int prefix = NegativeZeroPrefix; prefix < NegativeUnitPrefix; prefix++)
        {
            uint raw = (uint)prefix << 16;
            mismatches += CheckBucketEndpoints(
                momentKind,
                codebook,
                lookup,
                prefix,
                BitConverter.UInt32BitsToSingle(raw | LowBitsMask),
                BitConverter.UInt32BitsToSingle(raw)
            );
        }

        return mismatches;
    }

    private static int CheckBucketEndpoints(
        OptimizerMomentKind momentKind,
        ReadOnlySpan<float> codebook,
        Q8MomentLookupTable lookup,
        int prefix,
        float lowValue,
        float highValue
    )
    {
        byte expectedLow = OptimizedSimdOptimizerTests.ReferenceFindNearestCode(lowValue, codebook);
        byte expectedHigh = OptimizedSimdOptimizerTests.ReferenceFindNearestCode(highValue, codebook);
        int mismatches = 0;
        if (lookup.PrefixLowerCodes[prefix] != expectedLow || expectedHigh - expectedLow > 1)
        {
            mismatches++;
        }

        if (OptimizerQ8MomentCodec.FindNearestCode(lowValue, momentKind) != expectedLow)
        {
            mismatches++;
        }

        if (OptimizerQ8MomentCodec.FindNearestCode(highValue, momentKind) != expectedHigh)
        {
            mismatches++;
        }

        return mismatches;
    }

    private static float[][] BuildPatternedReplacements(OptimizedParameterRegistry source)
    {
        float[][] values = new float[source.Count][];
        for (int index = 0; index < source.Count; index++)
        {
            int length = checked((int)source[index].Tensor.Descriptor.Shape.ElementCount);
            values[index] = new float[length];
            for (int element = 0; element < length; element++)
            {
                values[index][element] = ((((index * 19) + (element * 31)) % 89) - 44) / 64.0F;
            }
        }

        return values;
    }

    private static void WriteAllParameters(
        OptimizedParameterUpdate update,
        float[][] replacements,
        bool fullTensorWrites
    )
    {
        for (int index = 0; index < replacements.Length; index++)
        {
            float[] tensorValues = replacements[index];
            if (fullTensorWrites || tensorValues.Length == 1)
            {
                update.Write(index, 0UL, tensorValues);
                continue;
            }

            int split = Math.Max(1, tensorValues.Length / 3);
            update.Write(index, 0UL, tensorValues.AsSpan(0, split));
            update.Write(index, (ulong)split, tensorValues.AsSpan(split));
        }
    }
}
