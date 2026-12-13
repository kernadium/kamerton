using System;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.Engine.Neurons;
using Kamerton.Educational.Engine.ScalarSemantics;
using Kamerton.Educational.RandomNumberGeneration;
using Kamerton.Educational.Tests.ScalarSemantics;
using Kamerton.RandomNumberGeneration;
using Xunit;

namespace Kamerton.Educational.Tests.Neurons;

/// <summary>Verifies the complete PRNG-001 neuron-reset address domain.</summary>
public sealed class WhenANeuronResetNormalAddressIsDerived
{
    /// <summary>Verifies the three slice roles and both attempt-lane transitions.</summary>
    [Theory]
    [InlineData(1UL, 2UL, 0U, 0x4000_0000_0000_0080UL, 0, 1, Label = "up-row")]
    [InlineData(2UL, 2UL, 0U, 0x4000_0000_0000_0100UL, 0, 1, Label = "gate-row")]
    [InlineData(3UL, 1UL, 0U, 0x4000_0000_0000_0180UL, 0, 1, Label = "down-column")]
    [InlineData(1UL, 2UL, 1U, 0x4000_0000_0000_0080UL, 2, 3, Label = "second-lane-pair")]
    [InlineData(1UL, 2UL, 2U, 0x4000_0000_0000_0081UL, 0, 1, Label = "next-stream")]
    public void ShouldMatchProtectedCoordinateWhenSmallAddressIsDerived(
        ulong randomMatrixOrdinal,
        ulong elementIndex,
        uint samplerAttempt,
        ulong expectedStreamId,
        int expectedFirstLane,
        int expectedSecondLane
    )
    {
        // Given: the first reset generation and one exact slice coordinate.

        // When: the coordinate is mapped into the reserved reset domain.
        (ulong streamId, ulong blockCounter, int firstLane, int secondLane) = NeuronResetNormalSampler.Address(
            1,
            randomMatrixOrdinal,
            elementIndex,
            samplerAttempt
        );

        // Then: stream, row-major counter, and lane pair match the canonical KAT.
        Assert.Equal(expectedStreamId, streamId);
        Assert.Equal(elementIndex, blockCounter);
        Assert.Equal(expectedFirstLane, firstLane);
        Assert.Equal(expectedSecondLane, secondLane);
    }

    /// <summary>Verifies both the generation stride and complete terminal coordinate.</summary>
    [Theory]
    [InlineData(2, 1UL, 2UL, 0U, 0x4000_0008_F0D1_8180UL, 0, 1, Label = "generation-stride")]
    [InlineData(
        30_023_997,
        300_000_000UL,
        4_611_686_014_132_420_608UL,
        255U,
        0x4FFF_FFFD_2D8C_BC7FUL,
        2,
        3,
        Label = "complete-domain-boundary"
    )]
    public void ShouldMatchProtectedCoordinateWhenLargeAddressIsDerived(
        int neuronResetGeneration,
        ulong randomMatrixOrdinal,
        ulong elementIndex,
        uint samplerAttempt,
        ulong expectedStreamId,
        int expectedFirstLane,
        int expectedSecondLane
    )
    {
        // Given: a generation, matrix, element, and attempt at a protected large boundary.

        // When: checked arithmetic derives the complete address.
        (ulong streamId, ulong blockCounter, int firstLane, int secondLane) = NeuronResetNormalSampler.Address(
            neuronResetGeneration,
            randomMatrixOrdinal,
            elementIndex,
            samplerAttempt
        );

        // Then: the generation stride or terminal address matches the canonical KAT.
        Assert.Equal(expectedStreamId, streamId);
        Assert.Equal(elementIndex, blockCounter);
        Assert.Equal(expectedFirstLane, firstLane);
        Assert.Equal(expectedSecondLane, secondLane);
    }

    /// <summary>Verifies no coordinate can widen any edge of the finite reset domain.</summary>
    [Theory]
    [InlineData(0, 1UL, 0UL, 0U, "neuronResetGeneration", Label = "zero-generation")]
    [InlineData(30_023_998, 1UL, 0UL, 0U, "neuronResetGeneration", Label = "generation-tail")]
    [InlineData(1, 0UL, 0UL, 0U, "randomMatrixOrdinal", Label = "input-matrix")]
    [InlineData(1, 300_000_001UL, 0UL, 0U, "randomMatrixOrdinal", Label = "output-matrix")]
    [InlineData(1, 1UL, 4_611_686_014_132_420_609UL, 0U, "elementIndex", Label = "element-tail")]
    [InlineData(1, 1UL, 0UL, 256U, "samplerAttempt", Label = "attempt-tail")]
    public void ShouldRejectCoordinateWhenAddressIsOutsideDomain(
        int neuronResetGeneration,
        ulong randomMatrixOrdinal,
        ulong elementIndex,
        uint samplerAttempt,
        string expectedParameterName
    )
    {
        // Given: one coordinate immediately outside the complete domain.

        // When: address derivation validates the complete coordinate.
        RandomInputException error = Assert.Throws<RandomInputException>(() =>
            NeuronResetNormalSampler.Address(neuronResetGeneration, randomMatrixOrdinal, elementIndex, samplerAttempt)
        );

        // Then: no partially valid address is returned and the failed coordinate is named.
        Assert.Equal(expectedParameterName, error.ParamName);
        Assert.Contains("outside", error.Message, StringComparison.Ordinal);
    }
}

/// <summary>Verifies exact reset-normal and complete-slice materialization.</summary>
public sealed class WhenNeuronResetWeightsAreMaterialized
{
    /// <summary>Verifies three canonical conversion coordinates, including the terminal domain.</summary>
    [Theory]
    [InlineData(1, 2UL, 7UL, 0x3EC2_54EDU, Label = "generation-one")]
    [InlineData(2, 2UL, 7UL, 0x3F56_14B4U, Label = "generation-two")]
    [InlineData(
        30_023_997,
        300_000_000UL,
        4_611_686_014_132_420_608UL,
        0xBFBB_EA34U,
        Label = "complete-domain-boundary"
    )]
    public void ShouldMatchCanonicalBitsWhenNeuronResetNormalIsConverted(
        int neuronResetGeneration,
        ulong randomMatrixOrdinal,
        ulong elementIndex,
        uint expectedBits
    )
    {
        // Given: an identified canonical binary32 normal-math provider.
        INormalMath normalMath = CanonicalNormalMath();

        // When: the exact reset coordinate is converted through Philox and Marsaglia polar.
        float observed = NeuronResetNormalSampler.Convert(
            0x0123UL,
            neuronResetGeneration,
            randomMatrixOrdinal,
            elementIndex,
            normalMath
        );

        // Then: the resulting binary32 bits match the canonical reference KAT.
        Assert.Equal(expectedBits, BitConverter.SingleToUInt32Bits(observed));
    }

    /// <summary>Verifies role ordinals, row-major rows, column stride, and H_FANIN scaling.</summary>
    [Fact]
    public void ShouldMatchCanonicalSlicesWhenRowAndColumnAreMaterialized()
    {
        // Given: the canonical D=2, F=3 block-zero/intermediate-one reset coordinate.
        ModelConfiguration configuration = Configuration();
        NeuronResetSliceAddress address = new(0, 1, 1);

        // When: all three PRNG-owned weight slices are privately materialized.
        NeuronResetWeightSlices candidate = NeuronResetWeightMaterializer.Materialize(
            configuration,
            0x123UL,
            address,
            CanonicalNormalMath()
        );

        // Then: ordinals 1/2/3 and row indices 2,3 versus column indices 1,4 match canonical bits.
        Assert.Equal([0x3FB9_C173U, 0xBF93_1EC2U], Bits(candidate.UpProjectionRow));
        Assert.Equal([0xBE0B_5462U, 0xBF10_6CB5U], Bits(candidate.GateProjectionRow));
        Assert.Equal([0x3F54_3AEFU, 0x3E6E_1D75U], Bits(candidate.DownProjectionColumn));
        Assert.Same(address, candidate.SliceAddress);
    }

    /// <summary>Verifies invalid action coordinates refuse before any destination sampling.</summary>
    [Theory]
    [InlineData(-1, 1, 1, "sliceAddress", Label = "negative-block")]
    [InlineData(1, 1, 1, "sliceAddress", Label = "block-tail")]
    [InlineData(0, -1, 1, "sliceAddress", Label = "negative-intermediate")]
    [InlineData(0, 3, 1, "sliceAddress", Label = "intermediate-tail")]
    [InlineData(0, 1, 0, "neuronResetGeneration", Label = "zero-generation")]
    [InlineData(0, 1, 30_023_998, "neuronResetGeneration", Label = "generation-tail")]
    public void ShouldRejectBeforeSamplingWhenSliceCoordinateIsInvalid(
        int blockNumber,
        int intermediateIndex,
        int neuronResetGeneration,
        string expectedParameterName
    )
    {
        // Given: one invalid action coordinate and a math provider that must stay untouched.
        LateFailureNormalMath normalMath = new(
            new InvalidOperationException("Invalid coordinates must refuse before sampling.")
        );

        // When: the complete slice coordinate is validated.
        RandomInputException error = Assert.Throws<RandomInputException>(() =>
            NeuronResetWeightMaterializer.Materialize(
                Configuration(),
                0x123UL,
                new NeuronResetSliceAddress(blockNumber, intermediateIndex, neuronResetGeneration),
                normalMath
            )
        );

        // Then: refusal precedes destination sampling and identifies the rejected input.
        Assert.Equal(expectedParameterName, error.ParamName);
        Assert.Equal(0, normalMath.LogCallCount);
    }

    /// <summary>Verifies the completed candidate owns every returned weight slice.</summary>
    [Fact]
    public void ShouldRetainCapturedValuesWhenSourceArraysMutate()
    {
        // Given: caller-owned source arrays used to construct one complete candidate.
        float[] upProjectionRow = [1.0F];
        float[] gateProjectionRow = [2.0F];
        float[] downProjectionColumn = [3.0F];
        NeuronResetWeightSlices candidate = new(
            new NeuronResetSliceAddress(0, 0, 1),
            upProjectionRow,
            gateProjectionRow,
            downProjectionColumn
        );

        // When: the caller mutates every source array after construction.
        upProjectionRow[0] = 4.0F;
        gateProjectionRow[0] = 5.0F;
        downProjectionColumn[0] = 6.0F;

        // Then: the private candidate retains only its captured values.
        Assert.Equal([0x3F80_0000U], Bits(candidate.UpProjectionRow));
        Assert.Equal([0x4000_0000U], Bits(candidate.GateProjectionRow));
        Assert.Equal([0x4040_0000U], Bits(candidate.DownProjectionColumn));
    }

    /// <summary>Verifies a late sampler failure cannot expose partially materialized slices.</summary>
    [Fact]
    public void ShouldPublishNothingWhenNormalMathFailsDuringLastSlice()
    {
        // Given: a provider that fails on the sixth accepted sample, in the down-column tail.
        InvalidOperationException failure = new("injected late neuron-reset sampling failure");
        LateFailureNormalMath normalMath = new(failure);
        NeuronResetWeightSlices? published = null;

        // When: complete-slice materialization reaches the injected late failure.
        InvalidOperationException observed = Assert.Throws<InvalidOperationException>(() =>
            published = NeuronResetWeightMaterializer.Materialize(
                Configuration(),
                0x123UL,
                new NeuronResetSliceAddress(0, 1, 1),
                normalMath
            )
        );

        // Then: the exact failure escapes after five completed values and no candidate publishes.
        Assert.Same(failure, observed);
        Assert.Null(published);
        Assert.Equal(6, normalMath.LogCallCount);
    }

    private static uint[] Bits(ReadOnlySpan<float> values)
    {
        uint[] bits = new uint[values.Length];
        for (int index = 0; index < values.Length; index++)
        {
            bits[index] = BitConverter.SingleToUInt32Bits(values[index]);
        }

        return bits;
    }

    private static CorrectlyRoundedBinary32NormalMath CanonicalNormalMath()
    {
        StrictScalarSemanticsAssessment assessment = StrictScalarSemantics.Evaluate(
            new StrictScalarSemanticsTestOperations()
        );
        return CorrectlyRoundedBinary32NormalMath.Create(assessment.BatteryRevision);
    }

    private static ModelConfiguration Configuration()
    {
        return new ModelConfiguration(
            inputWidth: 2,
            modelWidth: 2,
            intermediateWidth: 3,
            blockCount: 1,
            outputWidth: 2,
            outputBias: false,
            rmsEpsilon: 1.0E-6
        );
    }
}

internal sealed class LateFailureNormalMath(InvalidOperationException failure) : INormalMath
{
    internal int LogCallCount { get; private set; }

    string INormalMath.Identity => "late_failure_neuron_reset_test_double";

    float INormalMath.Log32(float value)
    {
        Assert.True(value is > 0.0F and < 1.0F);
        LogCallCount++;
        return LogCallCount < 6 ? -0.5F : throw failure;
    }

    float INormalMath.Divide32(float numerator, float denominator)
    {
        Assert.Equal(1.0F, numerator);
        Assert.True(denominator is > 0.0F and < 1.0F);
        return 1.0F;
    }

    float INormalMath.SquareRoot32(float value)
    {
        Assert.Equal(1.0F, value);
        return 1.0F;
    }
}
