using System;
using System.Buffers.Binary;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.Engine;
using Kamerton.Educational.Engine.Parameter;
using Kamerton.Educational.Optimizer;
using Kamerton.Educational.Optimizer.AdamW;
using Kamerton.Educational.Optimizer.Q8;
using Kamerton.Educational.Optimizer.State;
using Kamerton.Educational.Runner.Optimizer;
using Kamerton.Educational.Tests.Optimizer.AdamW;
using Kamerton.Educational.Tests.Parameter.Registry;
using Kamerton.OptimizerSupport;
using Xunit;

namespace Kamerton.Educational.Tests.Optimizer.Q8;

/// <summary>Verifies complete hybrid-q8 optimizer-step block transitions.</summary>
public sealed class HybridOptimizerStepTests
{
    /// <summary>Verifies the first active q8 step matches exact AdamW and codec bits.</summary>
    [Fact]
    public void ShouldMatchFreshQ8KnownAnswerWhenFirstActiveStepIsApplied()
    {
        // Given: Fresh hybrid state whose q8-eligible matrix has one active scalar gradient
        HybridOptimizerStepFixture fixture = HybridOptimizerStepTestData.Create(
            seedNonfreshMoments: false,
            gradientElement: 0,
            gradientValue: 0.5F
        );

        // When: One complete optimizer step decodes, updates, and re-encodes the matrix
        HybridOptimizerStepResult result = HybridOptimizerStepTestData.Apply(
            fixture,
            HybridOptimizerStepTestData.Freeze(fixture, [])
        );

        // Then: Parameter, logical moments, q8 codes, and q8 scales match exact first-step bits
        BlockwiseQ8MomentStorage nextFirst = Assert.IsType<BlockwiseQ8MomentStorage>(
            result.Candidate.OptimizerState.Payload[0].FirstMoment
        );
        BlockwiseQ8MomentStorage nextSecond = Assert.IsType<BlockwiseQ8MomentStorage>(
            result.Candidate.OptimizerState.Payload[0].SecondMoment
        );
        byte[] expectedFirstCodes = new byte[HybridOptimizerStepTestData.Q8BlockElementCount];
        Array.Fill(expectedFirstCodes, OptimizerQ8Codebooks.SignedZeroCode);
        expectedFirstCodes[0] = OptimizerQ8Codebooks.UnitEndpointCode;
        byte[] expectedSecondCodes = new byte[HybridOptimizerStepTestData.Q8BlockElementCount];
        expectedSecondCodes[0] = OptimizerQ8Codebooks.UnitEndpointCode;
        Assert.Equal(16, nextFirst.Scales.Length);
        Assert.Equal(expectedFirstCodes, nextFirst.Codes[..expectedFirstCodes.Length].ToArray());
        Assert.Equal(expectedSecondCodes, nextSecond.Codes[..expectedSecondCodes.Length].ToArray());
        Assert.Equal(0x3D4C_CCD0U, HybridOptimizerStepTestData.Bits(nextFirst.Scales[0]));
        Assert.Equal(0x3983_1200U, HybridOptimizerStepTestData.Bits(nextSecond.Scales[0]));
        Assert.Equal(
            0x3D4C_CCD0U,
            HybridOptimizerStepTestData.Bits(
                OptimizerQ8MomentTraversal.Decode<OptimizerQ8Binary32Arithmetic>(nextFirst)[0]
            )
        );
        Assert.Equal(
            0x3983_1200U,
            HybridOptimizerStepTestData.Bits(
                OptimizerQ8MomentTraversal.Decode<OptimizerQ8Binary32Arithmetic>(nextSecond)[0]
            )
        );
        Assert.Equal(
            0x3F7D_2F1BU,
            HybridOptimizerStepTestData.Bits(HybridOptimizerStepTestData.ParameterValues(result.Parameters)[0])
        );
    }

    /// <summary>Verifies a mixed cohort block is re-encoded from one composite logical block.</summary>
    [Fact]
    public void ShouldReencodeOneCompositeBlockWhenFrozenAndActiveCohortsShareQ8Block()
    {
        // Given: One q8 block with a frozen first row, active later rows, and nonfresh moments
        HybridOptimizerStepFixture fixture = HybridOptimizerStepTestData.Create(
            seedNonfreshMoments: true,
            gradientElement: HybridOptimizerStepTestData.ModelWidth,
            gradientValue: 4.0F
        );
        FreezeSelection freeze = HybridOptimizerStepTestData.Freeze(fixture, ["0"]);
        BlockwiseQ8MomentStorage oldFirst = Assert.IsType<BlockwiseQ8MomentStorage>(
            fixture.State.Payload[0].FirstMoment
        );
        BlockwiseQ8MomentStorage oldSecond = Assert.IsType<BlockwiseQ8MomentStorage>(
            fixture.State.Payload[0].SecondMoment
        );
        float[] oldFirstLogical = OptimizerQ8MomentTraversal.Decode<OptimizerQ8Binary32Arithmetic>(oldFirst);
        float[] oldSecondLogical = OptimizerQ8MomentTraversal.Decode<OptimizerQ8Binary32Arithmetic>(oldSecond);
        MixedQ8BlockExpectation expected = HybridOptimizerStepTestData.MixedBlockExpectation(
            fixture,
            oldFirstLogical,
            oldSecondLogical
        );
        float[] oldParameters = HybridOptimizerStepTestData.ParameterValues(fixture.Parameters);

        // When: The complete optimizer applies the mixed freeze selection
        HybridOptimizerStepResult result = HybridOptimizerStepTestData.Apply(fixture, freeze);

        // Then: Frozen decoded values feed one shared re-encode while active values update
        BlockwiseQ8MomentStorage nextFirst = Assert.IsType<BlockwiseQ8MomentStorage>(
            result.Candidate.OptimizerState.Payload[0].FirstMoment
        );
        BlockwiseQ8MomentStorage nextSecond = Assert.IsType<BlockwiseQ8MomentStorage>(
            result.Candidate.OptimizerState.Payload[0].SecondMoment
        );
        Assert.Equal(
            HybridOptimizerStepTestData.ValueBits(oldFirstLogical.AsSpan(0, HybridOptimizerStepTestData.ModelWidth)),
            HybridOptimizerStepTestData.ValueBits(
                expected.FirstLogical.AsSpan(0, HybridOptimizerStepTestData.ModelWidth)
            )
        );
        Assert.Equal(
            HybridOptimizerStepTestData.ValueBits(oldSecondLogical.AsSpan(0, HybridOptimizerStepTestData.ModelWidth)),
            HybridOptimizerStepTestData.ValueBits(
                expected.SecondLogical.AsSpan(0, HybridOptimizerStepTestData.ModelWidth)
            )
        );
        Assert.Equal(expected.FirstEncodedBytes, HybridOptimizerStepTestData.BlockBytes(nextFirst, 0));
        Assert.Equal(expected.SecondEncodedBytes, HybridOptimizerStepTestData.BlockBytes(nextSecond, 0));
        Assert.NotEqual(
            Convert.ToHexString(HybridOptimizerStepTestData.BlockBytes(oldFirst, 0)),
            Convert.ToHexString(HybridOptimizerStepTestData.BlockBytes(nextFirst, 0))
        );
        Assert.NotEqual(
            Convert.ToHexString(HybridOptimizerStepTestData.BlockBytes(oldSecond, 0)),
            Convert.ToHexString(HybridOptimizerStepTestData.BlockBytes(nextSecond, 0))
        );
        Assert.NotEqual(
            Convert.ToHexString(oldFirst.Codes[..HybridOptimizerStepTestData.ModelWidth]),
            Convert.ToHexString(nextFirst.Codes[..HybridOptimizerStepTestData.ModelWidth])
        );
        Assert.NotEqual(
            Convert.ToHexString(oldSecond.Codes[..HybridOptimizerStepTestData.ModelWidth]),
            Convert.ToHexString(nextSecond.Codes[..HybridOptimizerStepTestData.ModelWidth])
        );
        float[] nextParameters = HybridOptimizerStepTestData.ParameterValues(result.Parameters);
        Assert.Equal(
            oldParameters[..HybridOptimizerStepTestData.ModelWidth],
            nextParameters[..HybridOptimizerStepTestData.ModelWidth]
        );
        Assert.NotEqual(
            HybridOptimizerStepTestData.Bits(oldParameters[HybridOptimizerStepTestData.ModelWidth]),
            HybridOptimizerStepTestData.Bits(nextParameters[HybridOptimizerStepTestData.ModelWidth])
        );
    }

    /// <summary>Verifies a wholly frozen q8 block bypasses decode and re-encode byte changes.</summary>
    [Fact]
    public void ShouldPreserveExactQ8BlockBytesWhenEveryOwningCohortIsFrozen()
    {
        // Given: A nonfresh first block whose four cohorts are frozen while the next block is active
        HybridOptimizerStepFixture fixture = HybridOptimizerStepTestData.Create(
            seedNonfreshMoments: true,
            gradientElement: HybridOptimizerStepTestData.Q8BlockElementCount,
            gradientValue: 4.0F
        );
        FreezeSelection freeze = HybridOptimizerStepTestData.Freeze(fixture, ["0", "1", "2", "3"]);
        BlockwiseQ8MomentStorage oldFirst = Assert.IsType<BlockwiseQ8MomentStorage>(
            fixture.State.Payload[0].FirstMoment
        );
        BlockwiseQ8MomentStorage oldSecond = Assert.IsType<BlockwiseQ8MomentStorage>(
            fixture.State.Payload[0].SecondMoment
        );
        byte[] oldFirstBlock = HybridOptimizerStepTestData.BlockBytes(oldFirst, 0);
        byte[] oldSecondBlock = HybridOptimizerStepTestData.BlockBytes(oldSecond, 0);
        float[] oldParameters = HybridOptimizerStepTestData.ParameterValues(fixture.Parameters);

        // When: The optimizer applies the selection across both frozen and active q8 blocks
        HybridOptimizerStepResult result = HybridOptimizerStepTestData.Apply(fixture, freeze);

        // Then: Frozen code-plus-scale bytes are exact while the adjacent active block advances
        BlockwiseQ8MomentStorage nextFirst = Assert.IsType<BlockwiseQ8MomentStorage>(
            result.Candidate.OptimizerState.Payload[0].FirstMoment
        );
        BlockwiseQ8MomentStorage nextSecond = Assert.IsType<BlockwiseQ8MomentStorage>(
            result.Candidate.OptimizerState.Payload[0].SecondMoment
        );
        Assert.Equal(oldFirstBlock, HybridOptimizerStepTestData.BlockBytes(nextFirst, 0));
        Assert.Equal(oldSecondBlock, HybridOptimizerStepTestData.BlockBytes(nextSecond, 0));
        Assert.NotEqual(
            Convert.ToHexString(HybridOptimizerStepTestData.BlockBytes(oldFirst, 1)),
            Convert.ToHexString(HybridOptimizerStepTestData.BlockBytes(nextFirst, 1))
        );
        Assert.NotEqual(
            Convert.ToHexString(HybridOptimizerStepTestData.BlockBytes(oldSecond, 1)),
            Convert.ToHexString(HybridOptimizerStepTestData.BlockBytes(nextSecond, 1))
        );
        float[] nextParameters = HybridOptimizerStepTestData.ParameterValues(result.Parameters);
        Assert.Equal(
            oldParameters[..HybridOptimizerStepTestData.Q8BlockElementCount],
            nextParameters[..HybridOptimizerStepTestData.Q8BlockElementCount]
        );
        Assert.NotEqual(
            HybridOptimizerStepTestData.Bits(oldParameters[HybridOptimizerStepTestData.Q8BlockElementCount]),
            HybridOptimizerStepTestData.Bits(nextParameters[HybridOptimizerStepTestData.Q8BlockElementCount])
        );
    }
}

file static class HybridOptimizerStepTestData
{
    // Derived: 64 x 64 reaches the 4096-element q8 threshold and gives four cohorts per block.
    internal const int ModelWidth = 64;

    // Contract: OPT-STATE-001 fixes tensor-local q8 blocks at 256 logical elements.
    internal const int Q8BlockElementCount = 256;

    internal static HybridOptimizerStepFixture Create(
        bool seedNonfreshMoments,
        int gradientElement,
        float gradientValue
    )
    {
        ModelConfiguration model = new(
            inputWidth: ModelWidth,
            modelWidth: ModelWidth,
            intermediateWidth: 1,
            blockCount: 1,
            outputWidth: 1,
            outputBias: false,
            rmsEpsilon: 1.0E-6
        );
        ParameterShapePlan plan = ParameterShapePlan.Create(model);
        CandidateFixture candidates = ParameterRegistryTestData.Candidates(model);
        ParameterRegistry parameters = ParameterRegistry.CreateInitial(model, candidates.Candidates);
        GradientRegistry gradients = CreateGradients(parameters, gradientElement, gradientValue);
        OptimizerConfiguration optimizer = new(
            OptimizerVariant.HybridBlockwiseAdamW8Bit,
            learningRate: 0.01,
            betaOne: 0.9,
            betaTwo: 0.999,
            optimizerEpsilon: 1.0E-8,
            weightDecay: 0.1,
            new OptimizerVariantPayload()
        );
        OptimizerState state = OptimizerStateFactory.Create(
            optimizer,
            plan,
            new OptimizerParameterSourceAdapter(parameters)
        );
        if (seedNonfreshMoments)
        {
            state = SeedNonfreshMoments(plan, state);
        }

        return new HybridOptimizerStepFixture(plan, optimizer, parameters, gradients, state);
    }

    internal static HybridOptimizerStepResult Apply(HybridOptimizerStepFixture fixture, FreezeSelection freezeSelection)
    {
        OptimizerStepRequest request = new(
            new OptimizerParameterSourceAdapter(fixture.Parameters),
            new OptimizerGradientSourceAdapter(fixture.Gradients),
            fixture.State,
            freezeSelection
        );
        OptimizerParameterUpdateTransactionAdapter transaction = new(fixture.Parameters);
        OptimizerStepCandidate candidate = new AdamWOptimizer(fixture.Optimizer, fixture.Plan).Step(
            request,
            transaction
        );
        OptimizerParameterSourceAdapter nextSource = Assert.IsType<OptimizerParameterSourceAdapter>(
            candidate.ParameterSource
        );
        return new HybridOptimizerStepResult(candidate, nextSource.Registry);
    }

    internal static FreezeSelection Freeze(HybridOptimizerStepFixture fixture, ReadOnlySpan<string> ordinals)
    {
        return FreezeSelection.Create(OptimizerCohortLayout.Create(fixture.Plan), ordinals);
    }

    internal static MixedQ8BlockExpectation MixedBlockExpectation(
        HybridOptimizerStepFixture fixture,
        ReadOnlySpan<float> oldFirstLogical,
        ReadOnlySpan<float> oldSecondLogical
    )
    {
        float[] first = oldFirstLogical[..Q8BlockElementCount].ToArray();
        float[] second = oldSecondLogical[..Q8BlockElementCount].ToArray();
        float[] parameters = ParameterValues(fixture.Parameters);
        float[] gradients = fixture.Gradients[0].Tensor.GetReadOnlyStorage<float>().ToArray();
        ParameterShapeDescriptor descriptor = fixture.Plan[0];
        for (int elementIndex = ModelWidth; elementIndex < Q8BlockElementCount; elementIndex++)
        {
            AdamWElementUpdate update = AdamWTestUpdate.Apply(
                fixture.Optimizer,
                descriptor,
                new AdamWElement(
                    parameters[elementIndex],
                    gradients[elementIndex],
                    first[elementIndex],
                    second[elementIndex]
                ),
                AdamWUpdateLaw.CorrectionFor(fixture.Optimizer.BetaOne, fixture.Optimizer.BetaTwo)
            );
            first[elementIndex] = update.FirstMoment;
            second[elementIndex] = update.SecondMoment;
        }

        return new MixedQ8BlockExpectation(
            first,
            second,
            EncodeBlockBytes(OptimizerMomentKind.First, first),
            EncodeBlockBytes(OptimizerMomentKind.Second, second)
        );
    }

    internal static byte[] BlockBytes(BlockwiseQ8MomentStorage storage, int blockNumber)
    {
        int codeOffset = checked(blockNumber * Q8BlockElementCount);
        int codeCount = Math.Min(Q8BlockElementCount, storage.Codes.Length - codeOffset);
        byte[] bytes = new byte[checked(codeCount + sizeof(float))];
        storage.Codes.Slice(codeOffset, codeCount).CopyTo(bytes);
        BinaryPrimitives.WriteUInt32LittleEndian(
            bytes.AsSpan(codeCount, sizeof(float)),
            Bits(storage.Scales[blockNumber])
        );
        return bytes;
    }

    internal static float[] ParameterValues(ParameterRegistry parameters)
    {
        return parameters[0].Tensor.GetReadOnlyStorage<float>().ToArray();
    }

    internal static uint Bits(float value)
    {
        return BitConverter.SingleToUInt32Bits(value);
    }

    internal static uint[] ValueBits(ReadOnlySpan<float> values)
    {
        uint[] bits = new uint[values.Length];
        for (int elementIndex = 0; elementIndex < values.Length; elementIndex++)
        {
            bits[elementIndex] = Bits(values[elementIndex]);
        }

        return bits;
    }

    private static GradientRegistry CreateGradients(
        ParameterRegistry parameters,
        int gradientElement,
        float gradientValue
    )
    {
        return SparseGradientTestData.FirstParameter(parameters, gradientElement, gradientValue);
    }

    private static OptimizerState SeedNonfreshMoments(ParameterShapePlan plan, OptimizerState freshState)
    {
        int elementCount = checked((int)plan[0].Shape.ElementCount);
        float[] first = new float[elementCount];
        float[] second = new float[elementCount];
        // Derived: dyadic seeds make the old shared scale smaller than the active update.
        first[0] = 0.25F;
        first[1] = 0.125F;
        first[ModelWidth] = 0.03125F;
        first[ModelWidth + 1] = -0.0625F;
        second[0] = 0.0009765625F;
        second[1] = 0.00048828125F;
        second[ModelWidth] = 0.000244140625F;
        OptimizerParameterMomentState[] entries = new OptimizerParameterMomentState[plan.Count];
        for (int parameterIndex = 0; parameterIndex < entries.Length; parameterIndex++)
        {
            entries[parameterIndex] = freshState.Payload[parameterIndex];
        }

        entries[0] = new OptimizerParameterMomentState(
            plan[0].Name,
            OptimizerQ8MomentCodec.Encode(plan[0], OptimizerMomentKind.First, first),
            OptimizerQ8MomentCodec.Encode(plan[0], OptimizerMomentKind.Second, second)
        );
        return OptimizerState.CreateAuthenticated(
            AdamWVariant.From(OptimizerVariant.HybridBlockwiseAdamW8Bit).CreatePayload(plan, entries),
            freshState.CohortAges,
            freshState.ParameterGenerationId
        );
    }

    private static byte[] EncodeBlockBytes(OptimizerMomentKind momentKind, ReadOnlySpan<float> logicalMoment)
    {
        byte[] codes = new byte[logicalMoment.Length];
        float scale = OptimizerQ8MomentCodec.EncodeBlock(momentKind, logicalMoment, codes);
        byte[] bytes = new byte[checked(codes.Length + sizeof(float))];
        codes.CopyTo(bytes, 0);
        BinaryPrimitives.WriteUInt32LittleEndian(bytes.AsSpan(codes.Length, sizeof(float)), Bits(scale));
        return bytes;
    }
}

file sealed record HybridOptimizerStepFixture(
    ParameterShapePlan Plan,
    OptimizerConfiguration Optimizer,
    ParameterRegistry Parameters,
    GradientRegistry Gradients,
    OptimizerState State
);

file sealed record HybridOptimizerStepResult(OptimizerStepCandidate Candidate, ParameterRegistry Parameters);

file sealed record MixedQ8BlockExpectation(
    float[] FirstLogical,
    float[] SecondLogical,
    byte[] FirstEncodedBytes,
    byte[] SecondEncodedBytes
);
