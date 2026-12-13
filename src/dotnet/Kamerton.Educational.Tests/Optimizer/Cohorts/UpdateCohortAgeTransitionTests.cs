using System;
using System.Globalization;
using System.Linq;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Educational.Optimizer;
using Kamerton.OptimizerSupport;
using Xunit;

namespace Kamerton.Educational.Tests.Optimizer.Cohorts;

/// <summary>Verifies strict binary32 update-cohort age transitions.</summary>
public sealed class UpdateCohortAgeTransitionTests
{
    /// <summary>Verifies repeated products use sequential binary32 multiplication at every age.</summary>
    [Fact]
    public void ShouldMatchFrozenProductBitsWhenCohortsReachLongAges()
    {
        // Given: fresh products and the canonical Adam beta values for one complete layout
        OptimizerCohortLayout layout = FreezeSelectionTests.CreateElevenCohortLayout();
        OptimizerConfiguration configuration = CreateConfiguration(betaTwo: 0.999);
        UpdateCohortAgeState ages = UpdateCohortAgeState.CreateFresh(layout.CohortCount);
        FreezeSelection allActive = FreezeSelection.Create(layout, []);
        (int Age, int FirstBits, int SecondBits)[] expectedByAge =
        [
            (1, 0x3F66_6666, 0x3F7F_BE77),
            (10, 0x3EB2_85F8, 0x3F7D_7397),
            (100, 0x37DE_D005, 0x3F67_A088),
            (963, 0x0000_0005, 0x3EC3_5CBB),
            (964, 0x0000_0004, 0x3EC3_2AB8),
            (965, 0x0000_0004, 0x3EC2_F8C2),
            (1_000, 0x0000_0004, 0x3EBC_4335),
            (10_000, 0x0000_0004, 0x383D_7ED2),
        ];
        int expectedIndex = 0;

        // When: the products reach every checkpoint only through another sequential apply transition
        for (int age = 1; age <= 10_000; age++)
        {
            ages = UpdateCohortAgeTransition.Advance(layout, configuration, ages, allActive);
            if (age == expectedByAge[expectedIndex].Age)
            {
                AssertEveryProductBit(ages.FirstBetaProduct, expectedByAge[expectedIndex].FirstBits);
                AssertEveryProductBit(ages.SecondBetaProduct, expectedByAge[expectedIndex].SecondBits);
                expectedIndex++;
            }
        }

        // Then: all checkpoints were visited and beta-one retained its subnormal fixed point
        Assert.Equal(expectedByAge.Length, expectedIndex);
        Assert.Equal(10_000UL, ages.UpdateCount);
    }

    /// <summary>Verifies one frozen cohort resumes from retained age without catch-up.</summary>
    [Fact]
    public void ShouldResumeFromRetainedAgeWhenFrozenCohortBecomesActive()
    {
        // Given: fresh D=2, F=3, L=1, O=2 ages with intermediate slice one at ordinal five
        OptimizerCohortLayout layout = FreezeSelectionTests.CreateElevenCohortLayout();
        Assert.Equal(11UL, layout.CohortCount);
        Assert.Equal(5UL, layout.GetIntermediateCohortOrdinal(0, 1));
        OptimizerConfiguration configuration = CreateConfiguration();
        UpdateCohortAgeState fresh = UpdateCohortAgeState.CreateFresh(layout.CohortCount);
        FreezeSelection freezeIntermediate = FreezeSelection.Create(layout, ["5"]);

        // When: one apply freezes ordinal five and the next request clears to all-active
        UpdateCohortAgeState frozen = UpdateCohortAgeTransition.Advance(
            layout,
            configuration,
            fresh,
            freezeIntermediate
        );
        UpdateCohortAgeState resumed = UpdateCohortAgeTransition.Advance(
            layout,
            configuration,
            frozen,
            FreezeSelection.Create(layout, [])
        );

        // Then: the selected cohort advances once while its active peer advances twice in R32
        AssertProductBits(fresh.FirstBetaProduct, cohortOrdinal: 5, 0x3F80_0000);
        AssertProductBits(frozen.FirstBetaProduct, cohortOrdinal: 5, 0x3F80_0000);
        AssertProductBits(frozen.SecondBetaProduct, cohortOrdinal: 5, 0x3F80_0000);
        AssertProductBits(resumed.FirstBetaProduct, cohortOrdinal: 5, 0x3F66_6666);
        AssertProductBits(resumed.SecondBetaProduct, cohortOrdinal: 5, 0x3F7D_70A4);
        AssertProductBits(resumed.FirstBetaProduct, cohortOrdinal: 4, 0x3F4F_5C28);
        AssertProductBits(resumed.SecondBetaProduct, cohortOrdinal: 4, 0x3F7A_E7D6);
        Assert.Equal(1UL, frozen.UpdateCount);
        Assert.Equal(2UL, resumed.UpdateCount);
    }

    /// <summary>Verifies an all-frozen apply changes only the diagnostic update count.</summary>
    [Fact]
    public void ShouldPreserveEveryProductBitWhenAllCohortsAreFrozen()
    {
        // Given: eleven distinct valid product bit patterns and every cohort selected as frozen
        OptimizerCohortLayout layout = FreezeSelectionTests.CreateElevenCohortLayout();
        float[] firstProducts = ProductBits(startBits: 0x3E80_0000);
        float[] secondProducts = ProductBits(startBits: 0x3F00_0000);
        UpdateCohortAgeState current = UpdateCohortAgeState.CreateAuthenticated(
            layout.CohortCount,
            firstProducts,
            secondProducts,
            updateCount: 41
        );
        FreezeSelection allFrozen = FreezeSelection.Create(
            layout,
            ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10"]
        );

        // When: the valid all-frozen optimizer-age transition succeeds
        UpdateCohortAgeState next = UpdateCohortAgeTransition.Advance(
            layout,
            CreateConfiguration(),
            current,
            allFrozen
        );

        // Then: both product vectors retain every bit and only update_count advances once
        Assert.Equal(ProductBitInventory(firstProducts), ProductBitInventory(next.FirstBetaProduct));
        Assert.Equal(ProductBitInventory(secondProducts), ProductBitInventory(next.SecondBetaProduct));
        Assert.Equal(42UL, next.UpdateCount);
        Assert.Equal(41UL, current.UpdateCount);
    }

    /// <summary>Verifies every graph dimension participates in selection authentication.</summary>
    /// <param name="inputWidth">The candidate input width.</param>
    /// <param name="modelWidth">The candidate model width.</param>
    /// <param name="intermediateWidth">The candidate intermediate width.</param>
    /// <param name="blockCount">The candidate block count.</param>
    /// <param name="outputWidth">The candidate output width.</param>
    [Theory]
    [InlineData(3, 2, 3, 1, 2, Label = "input-width")]
    [InlineData(2, 3, 3, 1, 2, Label = "model-width")]
    [InlineData(2, 2, 4, 1, 2, Label = "intermediate-width")]
    [InlineData(2, 2, 3, 2, 2, Label = "block-count")]
    [InlineData(2, 2, 3, 1, 3, Label = "output-width")]
    public void ShouldRefuseTransitionWhenSelectionLayoutDimensionDiffers(
        int inputWidth,
        int modelWidth,
        int intermediateWidth,
        int blockCount,
        int outputWidth
    )
    {
        // Given: a selection and a candidate layout differing in exactly one graph dimension
        OptimizerCohortLayout original = FreezeSelectionTests.CreateElevenCohortLayout();
        FreezeSelection selection = FreezeSelection.Create(original, ["5"]);
        OptimizerCohortLayout different = CreateLayout(
            inputWidth,
            modelWidth,
            intermediateWidth,
            blockCount,
            outputWidth
        );
        UpdateCohortAgeState ages = UpdateCohortAgeState.CreateFresh(different.CohortCount);

        // When: the selection is reused against a different parameter plan
        OptimizerException error = Assert.Throws<OptimizerException>(() =>
            UpdateCohortAgeTransition.Advance(different, CreateConfiguration(), ages, selection)
        );

        // Then: the exact layout mismatch is refused before any age candidate is built
        Assert.Contains("does not match the parameter plan", error.Message, StringComparison.Ordinal);
        Assert.Equal(0UL, ages.UpdateCount);
    }

    /// <summary>Verifies both age vectors must match the cohort count before an apply.</summary>
    /// <param name="shortenFirstProduct">Whether the first rather than the second product vector is too short.</param>
    [Theory]
    [InlineData(true, Label = "short-first-product")]
    [InlineData(false, Label = "short-second-product")]
    public void ShouldPreserveSourceAgesWhenAnAgeVectorIsTooShort(bool shortenFirstProduct)
    {
        // Given: a valid freeze selection and one age vector shorter than its cohort layout
        OptimizerCohortLayout layout = FreezeSelectionTests.CreateElevenCohortLayout();
        FreezeSelection selection = FreezeSelection.Create(layout, []);
        float[] firstProducts = ProductBits(startBits: 0x3E80_0000);
        float[] secondProducts = ProductBits(startBits: 0x3F00_0000);
        const ulong UpdateCount = 41;
        UpdateCohortAgeState current = new(
            shortenFirstProduct ? firstProducts[..^1] : firstProducts,
            shortenFirstProduct ? secondProducts : secondProducts[..^1],
            UpdateCount
        );
        string firstBefore = ProductBitInventory(current.FirstBetaProduct);
        string secondBefore = ProductBitInventory(current.SecondBetaProduct);

        // When: the age transition is attempted with the mismatched source
        OptimizerException error = Assert.Throws<OptimizerException>(() =>
            UpdateCohortAgeTransition.Advance(layout, CreateConfiguration(), current, selection)
        );

        // Then: the exact length refusal leaves both source vectors and the update receipt unchanged
        Assert.Equal("Cohort product length does not match OPT-AGE-001.", error.Message);
        Assert.Equal(firstBefore, ProductBitInventory(current.FirstBetaProduct));
        Assert.Equal(secondBefore, ProductBitInventory(current.SecondBetaProduct));
        Assert.Equal(UpdateCount, current.UpdateCount);
    }

    /// <summary>Verifies uint64 exhaustion refuses before any product movement.</summary>
    [Fact]
    public void ShouldRefuseTransitionWhenUpdateCountWouldOverflow()
    {
        // Given: an authenticated all-active age record already at uint64 maximum
        OptimizerCohortLayout layout = FreezeSelectionTests.CreateElevenCohortLayout();
        float[] products = new float[11];
        Array.Fill(products, 0.5F);
        UpdateCohortAgeState exhausted = UpdateCohortAgeState.CreateAuthenticated(
            layout.CohortCount,
            products,
            products,
            ulong.MaxValue
        );
        string beforeBits = ProductBitInventory(exhausted.FirstBetaProduct);

        // When: another optimizer apply attempts to advance its cohort ages
        OptimizerException error = Assert.Throws<OptimizerException>(() =>
            UpdateCohortAgeTransition.Advance(
                layout,
                CreateConfiguration(),
                exhausted,
                FreezeSelection.Create(layout, [])
            )
        );

        // Then: overflow is refused atomically and the immutable source remains byte-exact
        Assert.Contains("overflow", error.Message, StringComparison.OrdinalIgnoreCase);
        Assert.Equal(ulong.MaxValue, exhausted.UpdateCount);
        Assert.Equal(beforeBits, ProductBitInventory(exhausted.FirstBetaProduct));
    }

    private static void AssertProductBits(ReadOnlySpan<float> products, int cohortOrdinal, int expectedBits)
    {
        Assert.Equal(expectedBits, BitConverter.SingleToInt32Bits(products[cohortOrdinal]));
    }

    private static void AssertEveryProductBit(ReadOnlySpan<float> products, int expectedBits)
    {
        foreach (float product in products)
        {
            Assert.Equal(expectedBits, BitConverter.SingleToInt32Bits(product));
        }
    }

    private static OptimizerConfiguration CreateConfiguration(double betaTwo = 0.99)
    {
        return new OptimizerConfiguration(
            OptimizerVariant.AdamW32,
            learningRate: 0.01,
            betaOne: 0.9,
            betaTwo,
            optimizerEpsilon: 1.0E-8,
            weightDecay: 0.1,
            new OptimizerVariantPayload()
        );
    }

    private static OptimizerCohortLayout CreateLayout(
        int inputWidth,
        int modelWidth,
        int intermediateWidth,
        int blockCount,
        int outputWidth
    )
    {
        ModelConfiguration configuration = new(
            inputWidth,
            modelWidth,
            intermediateWidth,
            blockCount,
            outputWidth,
            outputBias: true,
            rmsEpsilon: 1.0E-6
        );
        return OptimizerCohortLayout.Create(ParameterShapePlan.Create(configuration));
    }

    private static float[] ProductBits(int startBits)
    {
        float[] products = new float[11];
        for (int cohortIndex = 0; cohortIndex < products.Length; cohortIndex++)
        {
            products[cohortIndex] = BitConverter.Int32BitsToSingle(startBits + cohortIndex);
        }

        return products;
    }

    private static string ProductBitInventory(ReadOnlySpan<float> products)
    {
        return string.Join(
            ",",
            products
                .ToArray()
                .Select(product => BitConverter.SingleToInt32Bits(product).ToString("x8", CultureInfo.InvariantCulture))
        );
    }
}
