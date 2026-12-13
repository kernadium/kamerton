using System;
using System.Globalization;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Optimized.Optimizer;
using Kamerton.Optimized.Optimizer.Cohort;
using Kamerton.Optimized.Optimizer.Q8;
using Kamerton.Optimized.Optimizer.State;
using Kamerton.OptimizerSupport;
using Xunit;
using static Kamerton.Optimized.Tests.Optimizer.OptimizerFacadeTestContext;

namespace Kamerton.Optimized.Tests.Optimizer;

/// <summary>Verifies cohort layout, freeze boundaries, and age transitions.</summary>
public sealed class WhenOptimizedOptimizerCohortsTransition
{
    /// <summary>Budgeting shares validated cohort dimensions without compiling per-parameter addresses.</summary>
    [Theory]
    [InlineData(false, Label = "without-output-bias")]
    [InlineData(true, Label = "with-output-bias")]
    public void ShouldMatchFullLayoutCountWhenOnlyCohortDimensionsAreRequired(bool bias)
    {
        // Given: Both supported terminal layouts and nontrivial bearing dimensions.
        ParameterShapePlan plan = ParameterShapePlan.Create(
            Model(modelWidth: 40, intermediateWidth: 30, outputBias: bias)
        );
        // When: The full address owner and count-only budget use the same validated dimensions.
        ulong count = OptimizerCohortLayout.CountCohorts(plan);
        OptimizerCohortLayout layout = OptimizerCohortLayout.Create(plan);
        ulong maximumOrdinal = 0;
        for (int parameter = 0; parameter < plan.Count; parameter++)
        {
            for (ulong element = 0; element < plan[parameter].Shape.ElementCount; element++)
            {
                maximumOrdinal = Math.Max(maximumOrdinal, layout.GetCohortOrdinal(parameter, element));
            }
        }
        // Then: Independently traversed compiled addresses, not the passed-through count, agree.
        Assert.Equal(checked(maximumOrdinal + 1), count);
    }

    /// <summary>Verifies output rows and their matching biases share update-age cohorts.</summary>
    [Fact]
    public void ShouldShareOutputCohortsWhenOutputBiasIsPresent()
    {
        // Given: A graph whose output projection owns both a matrix and a bias.
        ParameterShapePlan plan = ParameterShapePlan.Create(Model(outputBias: true));
        OptimizerCohortLayout layout = OptimizerCohortLayout.Create(plan);
        int weightIndex = Find(plan, GraphParameterRole.OutputProjectionWeight);
        int biasIndex = Find(plan, GraphParameterRole.OutputProjectionBias);

        // When: Each output row and bias element is mapped to its update cohort.
        ulong firstWeightCohort = layout.GetCohortOrdinal(weightIndex, 0);
        ulong secondWeightCohort = layout.GetCohortOrdinal(weightIndex, 2);

        // Then: Every row shares exactly one cohort with its corresponding bias.
        Assert.Equal(firstWeightCohort, layout.GetCohortOrdinal(weightIndex, 1));
        Assert.Equal(firstWeightCohort, layout.GetCohortOrdinal(biasIndex, 0));
        Assert.Equal(secondWeightCohort, layout.GetCohortOrdinal(weightIndex, 3));
        Assert.Equal(secondWeightCohort, layout.GetCohortOrdinal(biasIndex, 1));
        Assert.NotEqual(firstWeightCohort, secondWeightCohort);
    }

    /// <summary>Verifies sparse and complete bitmaps hold exact boundary cohorts.</summary>
    [Fact]
    public void ShouldHoldBoundaryCohortsWhenFreezeBitmapIsSparseOrComplete()
    {
        // Given: More than two bitmap words of fresh cohort products.
        ParameterShapePlan plan = ParameterShapePlan.Create(Model(modelWidth: 40, intermediateWidth: 30));
        OptimizerCohortLayout layout = OptimizerCohortLayout.Create(plan);
        OptimizerConfiguration optimizer = OptimizerFacadeTestContext.Optimizer();
        UpdateCohortAgeState current = UpdateCohortAgeState.CreateFresh(layout.CohortCount);
        string lastOrdinal = checked(layout.CohortCount - 1).ToString(CultureInfo.InvariantCulture);

        // When: Word-edge cohorts are sparse-frozen, then every cohort is frozen.
        FreezeSelection sparse = FreezeSelection.Create(layout, ["0", "63", "64", lastOrdinal]);
        UpdateCohortAgeState sparseNext = UpdateCohortAgeTransition.Advance(layout, optimizer, current, sparse);
        string[] allOrdinals = new string[checked((int)layout.CohortCount)];
        for (int index = 0; index < allOrdinals.Length; index++)
        {
            allOrdinals[index] = index.ToString(CultureInfo.InvariantCulture);
        }

        UpdateCohortAgeState heldNext = UpdateCohortAgeTransition.Advance(
            layout,
            optimizer,
            current,
            FreezeSelection.Create(layout, allOrdinals)
        );

        // Then: Bits 63/64 and both ends hold; active neighbors advance exactly once.
        Assert.Equal(Bits(1.0F), Bits(sparseNext.FirstBetaProduct[0]));
        Assert.Equal(Bits(1.0F), Bits(sparseNext.FirstBetaProduct[63]));
        Assert.Equal(Bits(1.0F), Bits(sparseNext.FirstBetaProduct[64]));
        Assert.Equal(Bits(1.0F), Bits(sparseNext.FirstBetaProduct[^1]));
        Assert.Equal(Bits(optimizer.BetaOne), Bits(sparseNext.FirstBetaProduct[62]));
        Assert.Equal(Bits(optimizer.BetaOne), Bits(sparseNext.FirstBetaProduct[65]));
        Assert.All(heldNext.FirstBetaProduct.ToArray(), value => Assert.Equal(1.0F, value));
        Assert.All(heldNext.SecondBetaProduct.ToArray(), value => Assert.Equal(1.0F, value));
        Assert.Equal(1UL, sparseNext.UpdateCount);
        Assert.Equal(1UL, heldNext.UpdateCount);
    }

    /// <summary>Verifies update-count overflow refuses before any age candidate can escape.</summary>
    [Fact]
    public void ShouldPreserveCurrentAgesWhenUpdateCountWouldOverflow()
    {
        // Given: Valid products whose non-correction receipt is already uint64 maximum.
        ParameterShapePlan plan = ParameterShapePlan.Create(Model());
        OptimizerCohortLayout layout = OptimizerCohortLayout.Create(plan);
        float[] first = new float[checked((int)layout.CohortCount)];
        float[] second = new float[first.Length];
        Array.Fill(first, 1.0F);
        Array.Fill(second, 1.0F);
        UpdateCohortAgeState current = UpdateCohortAgeState.CreateAuthenticated(
            layout.CohortCount,
            first,
            second,
            ulong.MaxValue
        );

        // When: A normal all-active age transition is requested.
        OptimizerException error = Assert.Throws<OptimizerException>(() =>
            UpdateCohortAgeTransition.Advance(
                layout,
                OptimizerFacadeTestContext.Optimizer(),
                current,
                FreezeSelection.Create(layout, [])
            )
        );

        // Then: Overflow is explicit and the authenticated source remains exact.
        Assert.Contains("overflow", error.Message, StringComparison.OrdinalIgnoreCase);
        Assert.Equal(ulong.MaxValue, current.UpdateCount);
        Assert.All(current.FirstBetaProduct.ToArray(), value => Assert.Equal(1.0F, value));
        Assert.All(current.SecondBetaProduct.ToArray(), value => Assert.Equal(1.0F, value));
    }

    /// <summary>Verifies malformed age-vector lengths refuse before changing source products or update count.</summary>
    /// <param name="truncateFirst">Whether to shorten the first product vector instead of the second.</param>
    [Theory]
    [InlineData(true, Label = "truncated-first-product")]
    [InlineData(false, Label = "truncated-second-product")]
    public void ShouldPreserveCurrentAgesWhenProductVectorLengthDiffersFromLayout(bool truncateFirst)
    {
        // Given: A valid layout and freeze selection paired with one truncated product vector.
        OptimizerCohortLayout layout = OptimizerCohortLayout.Create(ParameterShapePlan.Create(Model()));
        int expectedCount = checked((int)layout.CohortCount);
        float[] first = new float[expectedCount];
        float[] second = new float[expectedCount];
        for (int index = 0; index < expectedCount; index++)
        {
            first[index] = BitConverter.Int32BitsToSingle(0x3E80_0000 + index);
            second[index] = BitConverter.Int32BitsToSingle(0x3F00_0000 + index);
        }

        const ulong InitialUpdateCount = 19;
        UpdateCohortAgeState current = new(
            truncateFirst ? first[..^1] : first,
            truncateFirst ? second : second[..^1],
            InitialUpdateCount
        );
        int[] firstBefore = BitWords(current.FirstBetaProduct);
        int[] secondBefore = BitWords(current.SecondBetaProduct);

        // When: The optimized age transition validates the malformed source state.
        OptimizerException error = Assert.Throws<OptimizerException>(() =>
            UpdateCohortAgeTransition.Advance(
                layout,
                OptimizerFacadeTestContext.Optimizer(),
                current,
                FreezeSelection.Create(layout, [])
            )
        );

        // Then: The layout mismatch refuses atomically and leaves both vectors and update count intact.
        Assert.Equal("Cohort product length does not match OPT-AGE-001.", error.Message);
        Assert.Equal(firstBefore, BitWords(current.FirstBetaProduct));
        Assert.Equal(secondBefore, BitWords(current.SecondBetaProduct));
        Assert.Equal(InitialUpdateCount, current.UpdateCount);
    }

    /// <summary>Verifies mixed and entirely frozen q8 blocks preserve held values and bytes.</summary>
    [Fact]
    public void ShouldPreserveQ8BytesWhenCohortsArePartlyOrEntirelyFrozen()
    {
        // Given: Two 2,050-element input rows whose boundary shares one q8 block.
        ParameterShapePlan plan = ParameterShapePlan.Create(Model(inputWidth: 2050));
        OptimizerConfiguration optimizer = OptimizerFacadeTestContext.HybridOptimizer();
        OptimizerTestParameterSource source = new(
            plan,
            OptimizerFacadeTestContext.InitialGeneration,
            initialValue: 1.0F
        );
        OptimizerState initial = OptimizerStateFactory.Create(optimizer, plan, source);
        OptimizerCohortLayout layout = OptimizerCohortLayout.Create(plan);

        // When: First only row zero, then both input rows, are frozen for separate applies.
        OptimizerStepCandidate mixed = OptimizerStep.Apply(
            plan,
            optimizer,
            new OptimizerStepRequest(
                source,
                new OptimizerTestGradientSource(plan, source.GenerationId, gradientElement: 2050),
                initial,
                FreezeSelection.Create(layout, ["0"])
            ),
            new OptimizerTestParameterTransaction(plan, source)
        );
        OptimizerStepCandidate held = OptimizerStep.Apply(
            plan,
            optimizer,
            new OptimizerStepRequest(
                source,
                new OptimizerTestGradientSource(plan, source.GenerationId),
                initial,
                FreezeSelection.Create(layout, ["0", "1"])
            ),
            new OptimizerTestParameterTransaction(plan, source)
        );

        // Then: The mixed block updates only row one; the fully held q8 payload is byte-identical.
        OptimizerTestParameterSource mixedParameters = Assert.IsType<OptimizerTestParameterSource>(
            mixed.ParameterSource
        );
        OptimizerTestParameterSource heldParameters = Assert.IsType<OptimizerTestParameterSource>(held.ParameterSource);
        Assert.Equal(Bits(1.0F), Bits(mixedParameters.GetValue(0, 0)));
        Assert.NotEqual(Bits(1.0F), Bits(mixedParameters.GetValue(0, 2050)));
        Assert.Equal(Bits(1.0F), Bits(heldParameters.GetValue(0, 0)));
        Assert.Equal(Bits(1.0F), Bits(heldParameters.GetValue(0, 2050)));
        BlockwiseQ8MomentStorage mixedFirst = Assert.IsType<BlockwiseQ8MomentStorage>(
            mixed.OptimizerState.Payload[0].FirstMoment
        );
        BlockwiseQ8MomentStorage mixedSecond = Assert.IsType<BlockwiseQ8MomentStorage>(
            mixed.OptimizerState.Payload[0].SecondMoment
        );
        float[] mixedFirstValues = OptimizerQ8MomentTraversal.Decode<OptimizerQ8Binary32Arithmetic>(mixedFirst);
        float[] mixedSecondValues = OptimizerQ8MomentTraversal.Decode<OptimizerQ8Binary32Arithmetic>(mixedSecond);
        Assert.Equal(Bits(0.0F), Bits(mixedFirstValues[0]));
        Assert.Equal(Bits(0.0F), Bits(mixedSecondValues[0]));
        Assert.NotEqual(Bits(0.0F), Bits(mixedFirstValues[2050]));
        Assert.NotEqual(Bits(0.0F), Bits(mixedSecondValues[2050]));

        BlockwiseQ8MomentStorage beforeFirst = Assert.IsType<BlockwiseQ8MomentStorage>(initial.Payload[0].FirstMoment);
        BlockwiseQ8MomentStorage beforeSecond = Assert.IsType<BlockwiseQ8MomentStorage>(
            initial.Payload[0].SecondMoment
        );
        BlockwiseQ8MomentStorage afterFirst = Assert.IsType<BlockwiseQ8MomentStorage>(
            held.OptimizerState.Payload[0].FirstMoment
        );
        BlockwiseQ8MomentStorage afterSecond = Assert.IsType<BlockwiseQ8MomentStorage>(
            held.OptimizerState.Payload[0].SecondMoment
        );
        Assert.Equal(beforeFirst.Codes.ToArray(), afterFirst.Codes.ToArray());
        Assert.Equal(BitWords(beforeFirst.Scales), BitWords(afterFirst.Scales));
        Assert.Equal(beforeSecond.Codes.ToArray(), afterSecond.Codes.ToArray());
        Assert.Equal(BitWords(beforeSecond.Scales), BitWords(afterSecond.Scales));
    }

    private static int[] BitWords(ReadOnlySpan<float> values)
    {
        int[] words = new int[values.Length];
        for (int index = 0; index < values.Length; index++)
        {
            words[index] = Bits(values[index]);
        }

        return words;
    }
}

/// <summary>Measures caller allocations without concurrent test collections.</summary>
[Collection(nameof(SerialAllocationMeasurements))]
[Trait("Category", "Allocation")]
public sealed class OptimizerCohortAllocationTests
{
    /// <summary>Counting uses bounded bearing descriptors, not an address array proportional to the plan.</summary>
    [Fact]
    public void ShouldCountCohortsWhenParameterAddressesMustNotBeMaterialized()
    {
        // Given: A bounded regression would allocate about half a MiB, never thirteen GiB.
        ParameterShapePlan plan = ParameterShapePlan.Create(new ModelConfiguration(1, 1, 1, 4096, 1, false, 1.0E-6));
        _ = OptimizerCohortLayout.CountCohorts(plan);
        long before = GC.GetAllocatedBytesForCurrentThread();
        // When: The count-only owner reads fixed bearing indices, never enumerating the plan.
        ulong count = OptimizerCohortLayout.CountCohorts(plan);
        long allocated = GC.GetAllocatedBytesForCurrentThread() - before;
        // Then: The 16 KiB test allowance covers fixed descriptors, not even this bounded address array.
        Assert.Equal(8195UL, count);
        Assert.InRange(allocated, 0, 16 * 1024);
    }
}
