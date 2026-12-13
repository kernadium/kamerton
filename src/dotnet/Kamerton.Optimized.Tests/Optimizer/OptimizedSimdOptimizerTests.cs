using System;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.DataTypes;
using Kamerton.Optimized.Optimizer;
using Kamerton.Optimized.Optimizer.Cohort;
using Kamerton.Optimized.Optimizer.Q8;
using Kamerton.Optimized.Optimizer.State;
using Kamerton.OptimizerSupport;
using Kamerton.TensorPack;
using Xunit;
using static Kamerton.Optimized.Tests.Optimizer.OptimizerFacadeTestContext;
using static Kamerton.Optimized.Tests.Optimizer.WhenOptimizedQ8MomentBlocksAreTranscoded;

namespace Kamerton.Optimized.Tests.Optimizer;

/// <summary>
/// Verifies vectorized q8 threshold search, hardware binary32 RNE arithmetic, and SIMD AdamW block updates
/// against exact scalar semantics and exception precedence.
/// </summary>
public sealed class OptimizedSimdOptimizerTests
{
    /// <summary>Verifies branchless threshold lookup matches exact distance selection on every boundary.</summary>
    /// <param name="firstMoment">Whether the signed first-moment codebook is selected.</param>
    [Theory]
    [InlineData(true, Label = "signed-first-moment")]
    [InlineData(false, Label = "unsigned-second-moment")]
    public void ShouldMatchExactDistanceSearchWhenProbingAllCodebookBoundaries(bool firstMoment)
    {
        // Given: Every entry, exact midpoint, and adjacent binary32 neighbor for the authenticated codebook.
        OptimizerMomentKind momentKind = firstMoment ? OptimizerMomentKind.First : OptimizerMomentKind.Second;
        ReadOnlySpan<float> codebook = OptimizerQ8MomentTraversal.Codebook(momentKind);
        float[] probes = BuildBoundaryProbes(codebook);

        // When: The branchless threshold search evaluates every probe.
        int mismatchCount = 0;
        foreach (float probe in probes)
        {
            byte observed = OptimizerQ8MomentCodec.FindNearestCode(probe, momentKind);
            byte expected = ReferenceFindNearestCode(probe, codebook);
            if (observed != expected)
            {
                mismatchCount++;
            }
        }

        // Then: Every boundary, tie, zero sign, subnormal, and out-of-range value matches exactly.
        Assert.Equal(0, mismatchCount);
        if (momentKind == OptimizerMomentKind.First)
        {
            Assert.Equal(
                OptimizerQ8Codebooks.SignedZeroCode,
                OptimizerQ8MomentCodec.FindNearestCode(-0.0F, momentKind)
            );
            Assert.Equal(OptimizerQ8Codebooks.SignedZeroCode, OptimizerQ8MomentCodec.FindNearestCode(0.0F, momentKind));
        }
    }

    /// <summary>Verifies hardware q8 arithmetic refuses nonfinite operands and zero denominators.</summary>
    [Fact]
    public void ShouldRefuseQ8ArithmeticWhenOperandsAreNonFiniteOrZeroDenominator()
    {
        // Given: Nonfinite operands and signed zero denominators.
        // When: Exact q8 arithmetic checks its inputs.
        OptimizerException divideNaN = Assert.Throws<OptimizerException>(() =>
            OptimizerQ8Binary32Arithmetic.DivideRoundToEven(float.NaN, 1.0F)
        );
        OptimizerException multiplyInf = Assert.Throws<OptimizerException>(() =>
            OptimizerQ8Binary32Arithmetic.MultiplyRoundToEven(1.0F, float.PositiveInfinity)
        );
        DivideByZeroException zeroDenom = Assert.Throws<DivideByZeroException>(() =>
            OptimizerQ8Binary32Arithmetic.DivideRoundToEven(1.0F, -0.0F)
        );

        // Then: The exact refusal types and messages are preserved.
        Assert.Contains("finite binary32", divideNaN.Message, StringComparison.Ordinal);
        Assert.Contains("finite binary32", multiplyInf.Message, StringComparison.Ordinal);
        Assert.Contains("nonzero", zeroDenom.Message, StringComparison.Ordinal);
    }

    /// <summary>Verifies vectorized block decode matches scalar traversal across SIMD tail lengths.</summary>
    /// <param name="length">The block length covering partial, exact-vector, and full q8 blocks.</param>
    /// <param name="firstMoment">Whether the signed first-moment codebook is selected.</param>
    [Theory]
    [InlineData(1, true, Label = "signed-len-1")]
    [InlineData(7, true, Label = "signed-len-7")]
    [InlineData(8, true, Label = "signed-len-8")]
    [InlineData(17, true, Label = "signed-len-17")]
    [InlineData(256, true, Label = "signed-len-256")]
    [InlineData(1, false, Label = "unsigned-len-1")]
    [InlineData(15, false, Label = "unsigned-len-15")]
    [InlineData(256, false, Label = "unsigned-len-256")]
    public void ShouldMatchScalarQ8DecodeWhenBlockLengthsVaryAcrossVectorTails(int length, bool firstMoment)
    {
        // Given: Patterned valid moments spanning zero, tiny, and full-scale magnitudes.
        OptimizerMomentKind momentKind = firstMoment ? OptimizerMomentKind.First : OptimizerMomentKind.Second;
        float[] logical = new float[length];
        for (int index = 0; index < length; index++)
        {
            float raw = (((index * 37) % 101) - 50) / 64.0F;
            logical[index] = momentKind == OptimizerMomentKind.Second ? MathF.Abs(raw) : raw;
        }

        // When: The codec encodes and decodes the block via both the optimized and traversal paths.
        BlockwiseQ8MomentStorage encoded = OptimizerQ8MomentCodec.Encode(Descriptor(length), momentKind, logical);
        float[] fastDecoded = new float[length];
        OptimizerQ8MomentCodec.DecodeBlock(encoded, 0, fastDecoded);
        float[] traversalDecoded = OptimizerQ8MomentTraversal.Decode<OptimizerQ8Binary32Arithmetic>(encoded);

        // Then: Decoded binary32 bit patterns match element-for-element.
        Assert.Equal(Bits(traversalDecoded), Bits(fastDecoded));
    }

    /// <summary>Verifies SIMD second-moment validation keeps negative-before-NaN element order.</summary>
    [Fact]
    public void ShouldPreserveElementOrderRefusalWhenNegativePrecedesNaNInSecondMomentVector()
    {
        // Given: A vector-width second-moment block with a negative value before a NaN value.
        float[] values = new float[32];
        values[2] = -0.25F;
        values[5] = float.NaN;
        byte[] codes = new byte[32];
        Array.Fill(codes, (byte)0x5A);

        // When: Vectorized validation falls back to exact scalar order.
        OptimizerException error = Assert.Throws<OptimizerException>(() =>
            OptimizerQ8MomentCodec.EncodeBlock(OptimizerMomentKind.Second, values, codes)
        );

        // Then: The earlier negative element wins over the later NaN and destination bytes remain untouched.
        Assert.Contains("nonnegative", error.Message, StringComparison.Ordinal);
        Assert.All(codes, code => Assert.Equal((byte)0x5A, code));
    }

    /// <summary>Verifies SIMD AdamW block updates match scalar Apply across vector and tail lengths.</summary>
    /// <param name="length">The span length covering partial, vector-aligned, and full-block widths.</param>
    [Theory]
    [InlineData(1, Label = "len-1")]
    [InlineData(7, Label = "len-7")]
    [InlineData(8, Label = "len-8")]
    [InlineData(16, Label = "len-16")]
    [InlineData(31, Label = "len-31")]
    [InlineData(256, Label = "len-256")]
    public void ShouldMatchScalarAdamWBitForBitWhenBlockLengthsVary(int length)
    {
        // Given: Parameter and cohort plans with identical patterned inputs for scalar and block paths.
        OptimizerConfiguration configuration = HybridOptimizer();
        AdamWParameterUpdatePlan parameterPlan = AdamWUpdateLaw.CreateParameterPlan(configuration, Descriptor(length));
        AdamWCohortUpdatePlan cohortPlan = AdamWUpdateLaw.BindCohort(configuration.BetaOne, configuration.BetaTwo);
        (float[] pVec, float[] gradients, float[] mVec, float[] vVec) = CreateAdamWInputs(length);
        float[] pScalar = (float[])pVec.Clone();
        float[] mScalar = (float[])mVec.Clone();
        float[] vScalar = (float[])vVec.Clone();

        // When: Both the vectorized block path and the scalar microsite path run on identical inputs.
        AdamWUpdateLaw.ApplyBlock(parameterPlan, cohortPlan, pVec, gradients, mVec, vVec);
        for (int index = 0; index < length; index++)
        {
            AdamWElementUpdate update = AdamWUpdateLaw.Apply(
                parameterPlan,
                cohortPlan,
                pScalar[index],
                gradients[index],
                mScalar[index],
                vScalar[index]
            );
            pScalar[index] = update.MasterParameter;
            mScalar[index] = update.FirstMoment;
            vScalar[index] = update.SecondMoment;
        }

        // Then: Every output master parameter, first moment, and second moment is bit-for-bit identical.
        Assert.Equal(Bits(pScalar), Bits(pVec));
        Assert.Equal(Bits(mScalar), Bits(mVec));
        Assert.Equal(Bits(vScalar), Bits(vVec));
    }

    /// <summary>Verifies SIMD AdamW fault replay preserves exact exception type and role per lane.</summary>
    /// <param name="faultIndex">The lane index where the fault is injected.</param>
    /// <param name="faultKind">Which input or intermediate faults.</param>
    /// <param name="expectedMessageFragment">The expected role or refusal text.</param>
    [Theory]
    [InlineData(0, "negative-v", "nonnegative", Label = "lane-0-negative-v")]
    [InlineData(5, "grad-overflow", "gradient square", Label = "mid-lane-gradient-square-overflow")]
    [InlineData(15, "nan-param", "master parameter", Label = "high-lane-nan-parameter")]
    [InlineData(25, "inf-first", "first moment", Label = "tail-lane-inf-first-moment")]
    public void ShouldReplayExactScalarFaultWhenAdamWBlockHasInvalidLane(
        int faultIndex,
        string faultKind,
        string expectedMessageFragment
    )
    {
        // Given: A 27-element AdamW block with one injected invalid lane and an identical scalar reference.
        OptimizerConfiguration configuration = HybridOptimizer();
        AdamWParameterUpdatePlan parameterPlan = AdamWUpdateLaw.CreateParameterPlan(configuration, Descriptor(27));
        AdamWCohortUpdatePlan cohortPlan = AdamWUpdateLaw.BindCohort(configuration.BetaOne, configuration.BetaTwo);
        (float[] parameters, float[] gradients, float[] firstMoments, float[] secondMoments) = CreateAdamWInputs(27);
        InjectFault(faultKind, faultIndex, parameters, gradients, firstMoments, secondMoments);

        // When: The vectorized block update executes over the faulting lane.
        Exception error = Assert.ThrowsAny<Exception>(() =>
            AdamWUpdateLaw.ApplyBlock(parameterPlan, cohortPlan, parameters, gradients, firstMoments, secondMoments)
        );

        // Then: Exception type and role message match scalar AdamWUpdateLaw.Apply.
        Type expectedType = faultKind == "negative-v" ? typeof(OptimizerException) : typeof(NonFiniteException);
        Assert.IsType(expectedType, error);
        Assert.Contains(expectedMessageFragment, error.Message, StringComparison.OrdinalIgnoreCase);
    }

    /// <summary>Verifies mixed-age cohorts after a partial freeze match across one and four workers.</summary>
    [Fact]
    public void ShouldMatchAcrossWorkerCountsWhenCohortAgesAreMixedWithoutCurrentFreezes()
    {
        // Given: Two consecutive steps where step 1 freezes cohort 0 and step 2 runs unfrozen with mixed ages.
        ParameterShapePlan plan = ParameterShapePlan.Create(Model(inputWidth: 520));
        OptimizerConfiguration optimizer = HybridOptimizer();
        OptimizerCohortLayout layout = OptimizerCohortLayout.Create(plan);

        // When: Both one-worker and four-worker transitions run the same two-step mixed-age sequence.
        (float[][] oneParams, byte[] oneState) = RunMixedAgeSequence(plan, optimizer, layout, workerCount: 1);
        (float[][] fourParams, byte[] fourState) = RunMixedAgeSequence(plan, optimizer, layout, workerCount: 4);

        // Then: Parameters and serialized optimizer state are byte-identical.
        Assert.Equal(oneState, fourState);
        Assert.Equal(oneParams.Length, fourParams.Length);
        for (int index = 0; index < oneParams.Length; index++)
        {
            Assert.Equal(Bits(oneParams[index]), Bits(fourParams[index]));
        }
    }

    private static (float[][] Parameters, byte[] State) RunMixedAgeSequence(
        ParameterShapePlan plan,
        OptimizerConfiguration optimizer,
        OptimizerCohortLayout layout,
        int workerCount
    )
    {
        float[][] initial = CreatePatternedParameters(plan);
        OptimizerTestParameterSource source1 = new(plan, InitialGeneration, initial);
        OptimizerState state1 = OptimizerStateFactory.Create(optimizer, plan, source1);
        OptimizerStepCandidate step1 = OptimizerStep.Apply(
            plan,
            optimizer,
            new OptimizerStepRequest(
                source1,
                new PatternedGradientSource(plan, source1.GenerationId, seed: 1),
                state1,
                FreezeSelection.Create(layout, ["0"])
            ),
            new OptimizerTestParameterTransaction(plan, source1),
            workerCount
        );
        OptimizerTestParameterSource source2 = Assert.IsType<OptimizerTestParameterSource>(step1.ParameterSource);
        OptimizerStepCandidate step2 = OptimizerStep.Apply(
            plan,
            optimizer,
            new OptimizerStepRequest(
                source2,
                new PatternedGradientSource(plan, source2.GenerationId, seed: 2),
                step1.OptimizerState,
                FreezeSelection.Create(layout, [])
            ),
            new FreshGenerationTransaction(
                plan,
                source2,
                "3333333333333333333333333333333333333333333333333333333333333333"
            ),
            workerCount
        );
        OptimizerTestParameterSource finalSource = Assert.IsType<OptimizerTestParameterSource>(step2.ParameterSource);
        return (
            finalSource.Snapshot(),
            TensorPackCodec.WriteTensorPack(OptimizerStateRecords.CreateRecords(plan, step2.OptimizerState))
        );
    }

    private static float[][] CreatePatternedParameters(ParameterShapePlan plan)
    {
        float[][] values = new float[plan.Count][];
        for (int parameter = 0; parameter < plan.Count; parameter++)
        {
            values[parameter] = new float[checked((int)plan[parameter].Shape.ElementCount)];
            for (int element = 0; element < values[parameter].Length; element++)
            {
                values[parameter][element] = ((((element * 29) + (parameter * 13)) % 97) - 48) / 64.0F;
            }
        }

        return values;
    }

    private static (
        float[] Parameters,
        float[] Gradients,
        float[] FirstMoments,
        float[] SecondMoments
    ) CreateAdamWInputs(int length)
    {
        float[] parameters = new float[length];
        float[] gradients = new float[length];
        float[] firstMoments = new float[length];
        float[] secondMoments = new float[length];
        for (int index = 0; index < length; index++)
        {
            parameters[index] = (((index * 31) % 83) - 41) / 32.0F;
            gradients[index] = (((index * 19) % 73) - 36) / 64.0F;
            firstMoments[index] = (((index * 13) % 59) - 29) / 128.0F;
            secondMoments[index] = index == 0 ? -0.0F : ((index * 11) % 53) / 1024.0F;
        }

        return (parameters, gradients, firstMoments, secondMoments);
    }

    private static void InjectFault(
        string faultKind,
        int index,
        float[] parameters,
        float[] gradients,
        float[] firstMoments,
        float[] secondMoments
    )
    {
        switch (faultKind)
        {
            case "negative-v":
                secondMoments[index] = -1.0E-45F;
                break;
            case "grad-overflow":
                gradients[index] = 3.0E20F;
                break;
            case "nan-param":
                parameters[index] = float.NaN;
                break;
            case "inf-first":
                firstMoments[index] = float.PositiveInfinity;
                break;
            default:
                throw new InvalidOperationException($"Unknown fault kind: {faultKind}");
        }
    }

    private static float[] BuildBoundaryProbes(ReadOnlySpan<float> codebook)
    {
        float[] extras = [-2.0F, -1.0F, -1.0E-38F, -float.Epsilon, -0.0F, 0.0F, float.Epsilon, 1.0E-38F, 1.0F, 2.0F];
        float[] probes = new float[extras.Length + codebook.Length + ((codebook.Length - 1) * 3)];
        int cursor = 0;
        foreach (float extra in extras)
        {
            probes[cursor++] = extra;
        }

        for (int index = 0; index < codebook.Length; index++)
        {
            probes[cursor++] = codebook[index];
        }

        for (int lower = 0; lower < codebook.Length - 1; lower++)
        {
            float midpoint = (float)(0.5 * ((double)codebook[lower] + codebook[lower + 1]));
            probes[cursor++] = MathF.BitDecrement(midpoint);
            probes[cursor++] = midpoint;
            probes[cursor++] = MathF.BitIncrement(midpoint);
        }

        return probes;
    }

    internal static byte ReferenceFindNearestCode(float normalized, ReadOnlySpan<float> codebook)
    {
        byte bestCode = 0;
        double bestDistance = Math.Abs((double)normalized - codebook[0]);
        for (int code = 1; code < codebook.Length; code++)
        {
            double distance = Math.Abs((double)normalized - codebook[code]);
            if (distance < bestDistance)
            {
                bestDistance = distance;
                bestCode = (byte)code;
            }
        }

        return bestCode;
    }
}

file sealed class PatternedGradientSource(
    ParameterShapePlan plan,
    OptimizerParameterGenerationId sourceGeneration,
    int seed
) : IOptimizerGradientSource
{
    public int Count => plan.Count;

    public OptimizerParameterGenerationId SourceParameterGenerationId => sourceGeneration;

    public OptimizerRegistryEntryDescriptor GetDescriptor(int index)
    {
        ParameterShapeDescriptor descriptor = plan[index];
        return new OptimizerRegistryEntryDescriptor(descriptor.Name, descriptor.Shape);
    }

    public void CopyGradientBlock(int index, ulong elementOffset, Span<float> destination)
    {
        for (int element = 0; element < destination.Length; element++)
        {
            int position = checked((int)elementOffset) + element;
            destination[element] = ((((position * 17) + (index * 7) + seed) % 89) - 44) / 32.0F;
        }
    }
}

file sealed class FreshGenerationTransaction(
    ParameterShapePlan plan,
    OptimizerTestParameterSource source,
    string nextGeneration
) : IOptimizerParameterUpdateTransaction
{
    private readonly float[][] values = source.Snapshot();

    public OptimizerParameterGenerationId SourceParameterGenerationId => source.GenerationId;

    public void WriteParameterBlock(int parameterIndex, ulong elementOffset, ReadOnlySpan<float> block)
    {
        block.CopyTo(values[parameterIndex].AsSpan(checked((int)elementOffset), block.Length));
    }

    public IOptimizerParameterSource Complete(OptimizerParameterGenerationId? resetGeneration = null)
    {
        return new OptimizerTestParameterSource(plan, resetGeneration?.Value ?? nextGeneration, values);
    }
}
