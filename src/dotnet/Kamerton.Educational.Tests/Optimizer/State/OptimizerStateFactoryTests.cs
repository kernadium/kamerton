using System;
using System.Security.Cryptography;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.Engine.Parameter;
using Kamerton.Educational.Optimizer.State;
using Kamerton.Educational.Runner.Optimizer;
using Kamerton.Educational.Tests.Parameter.Registry;
using Kamerton.OptimizerSupport;
using Xunit;

namespace Kamerton.Educational.Tests.Optimizer.State;

/// <summary>Verifies complete fresh optimizer state from authenticated engine parameters.</summary>
public sealed class OptimizerStateFactoryTests
{
    /// <summary>Verifies AdamW32 owns distinct positive-zero moments for every parameter.</summary>
    [Fact]
    public void ShouldCreateCompleteStateWhenAdamW32ParametersAreAuthenticated()
    {
        // Given: A complete biased parameter registry and AdamW32 configuration
        ModelConfiguration model = ModelConfiguration(
            inputWidth: 2,
            modelWidth: 2,
            intermediateWidth: 3,
            outputWidth: 2,
            outputBias: true
        );
        ParameterShapePlan plan = ParameterShapePlan.Create(model);
        ParameterRegistry registry = Registry(model);
        IOptimizerParameterSource source = new OptimizerParameterSourceAdapter(registry);

        // When: Fresh optimizer state is created from the authenticated registry
        OptimizerState state = OptimizerStateFactory.Create(
            OptimizerConfiguration(OptimizerVariant.AdamW32),
            plan,
            source
        );

        // Then: Every state field has its exact fresh value and generation binding
        Assert.Equal(OptimizerVariant.AdamW32, state.OptimizerVariant);
        Assert.IsType<OptimizerStatePayload>(state.Payload);
        Assert.Equal(plan.Count, state.Payload.Count);
        Assert.Equal(registry.ParameterGenerationId.Value, state.ParameterGenerationId.Value);
        for (int index = 0; index < state.Payload.Count; index++)
        {
            OptimizerParameterMomentState entry = state.Payload[index];
            Binary32MomentStorage first = Assert.IsType<Binary32MomentStorage>(entry.FirstMoment);
            Binary32MomentStorage second = Assert.IsType<Binary32MomentStorage>(entry.SecondMoment);
            Assert.Equal(plan[index].Name, entry.Name);
            Assert.Equal(plan[index].Shape.Dimensions.ToArray(), first.Shape.Dimensions.ToArray());
            Assert.NotSame(first, second);
            AssertPositiveZero(first.Values);
            AssertPositiveZero(second.Values);
        }

        Assert.Equal(11, state.CohortAges.FirstBetaProduct.Length);
        Assert.Equal(11, state.CohortAges.SecondBetaProduct.Length);
        AssertAllOne(state.CohortAges.FirstBetaProduct);
        AssertAllOne(state.CohortAges.SecondBetaProduct);
        Assert.Equal(0UL, state.CohortAges.UpdateCount);
    }

    /// <summary>Verifies hybrid fresh storage follows every role and q8 zero rule.</summary>
    [Fact]
    public void ShouldCreateCanonicalStorageWhenHybridMatricesAreEligible()
    {
        // Given: A one-block graph whose five matrices each contain exactly 4096 elements
        ModelConfiguration model = ModelConfiguration(
            inputWidth: 64,
            modelWidth: 64,
            intermediateWidth: 64,
            outputWidth: 64,
            outputBias: true
        );
        ParameterShapePlan plan = ParameterShapePlan.Create(model);

        // When: Fresh hybrid optimizer state is created
        OptimizerState state = OptimizerStateFactory.Create(
            OptimizerConfiguration(OptimizerVariant.HybridBlockwiseAdamW8Bit),
            plan,
            new OptimizerParameterSourceAdapter(Registry(model))
        );

        // Then: Five matrix pairs use q8 while every rank-one pair remains fp32
        Assert.Equal(OptimizerVariant.HybridBlockwiseAdamW8Bit, state.OptimizerVariant);
        Assert.IsType<OptimizerStatePayload>(state.Payload);
        int q8EntryCount = 0;
        for (int index = 0; index < state.Payload.Count; index++)
        {
            OptimizerParameterMomentState entry = state.Payload[index];
            OptimizerMomentStorageKind expected = OptimizerParameterSemantics.GetMomentStorageKind(
                OptimizerVariant.HybridBlockwiseAdamW8Bit,
                plan[index]
            );
            Assert.Equal(expected, entry.FirstMoment.StorageKind);
            Assert.Equal(expected, entry.SecondMoment.StorageKind);
            if (expected == OptimizerMomentStorageKind.BlockwiseQ8)
            {
                q8EntryCount++;
                BlockwiseQ8MomentStorage first = Assert.IsType<BlockwiseQ8MomentStorage>(entry.FirstMoment);
                BlockwiseQ8MomentStorage second = Assert.IsType<BlockwiseQ8MomentStorage>(entry.SecondMoment);
                Assert.Equal(4096, first.Codes.Length);
                Assert.Equal(16, first.Scales.Length);
                Assert.All(first.Codes.ToArray(), code => Assert.Equal(OptimizerQ8Codebooks.SignedZeroCode, code));
                Assert.All(second.Codes.ToArray(), code => Assert.Equal((byte)0, code));
                AssertPositiveZero(first.Scales);
                AssertPositiveZero(second.Scales);
            }
            else
            {
                AssertPositiveZero(Assert.IsType<Binary32MomentStorage>(entry.FirstMoment).Values);
                AssertPositiveZero(Assert.IsType<Binary32MomentStorage>(entry.SecondMoment).Values);
            }
        }

        Assert.Equal(5, q8EntryCount);
        Assert.Equal(320, state.CohortAges.FirstBetaProduct.Length);
        Assert.Equal(320, state.CohortAges.SecondBetaProduct.Length);
    }

    /// <summary>Verifies partial q8 blocks and cohort vectors match frozen known answers.</summary>
    [Fact]
    public void ShouldMatchKnownDigestsWhenHybridStateHasPartialBlocks()
    {
        // Given: A graph whose five matrices each contain 4097 elements and need 17 scales
        ModelConfiguration model = ModelConfiguration(
            inputWidth: 241,
            modelWidth: 17,
            intermediateWidth: 241,
            outputWidth: 241,
            outputBias: true
        );
        ParameterShapePlan plan = ParameterShapePlan.Create(model);

        // When: Fresh hybrid state is materialized from authenticated parameters
        OptimizerState state = OptimizerStateFactory.Create(
            OptimizerConfiguration(OptimizerVariant.HybridBlockwiseAdamW8Bit),
            plan,
            new OptimizerParameterSourceAdapter(Registry(model))
        );
        BlockwiseQ8MomentStorage first = Assert.IsType<BlockwiseQ8MomentStorage>(state.Payload[0].FirstMoment);
        BlockwiseQ8MomentStorage second = Assert.IsType<BlockwiseQ8MomentStorage>(state.Payload[0].SecondMoment);

        // Then: Codes, scales, products, and root receipt match independent KAT digests
        Assert.Equal(4097, first.Codes.Length);
        Assert.Equal(17, first.Scales.Length);
        Assert.Equal("43895bf0b037244730b845c1f030e974fb957e3a58ae5c5efb9a9b50d167dc11", Sha256(first.Codes));
        Assert.Equal("b587fa297299ce9c602e58292b51379402bf7b1074f6b18679c2fb871c917ca8", Sha256(second.Codes));
        Assert.Equal("1751ac12e70e15b4f76c16775cd329ae55973b612521dab2de828a5cdb6c8ab3", Sha256Binary32(first.Scales));
        Assert.Equal(
            "3ae677fafdcd1ab2e170f7e30706d8d8ddf56404a363484958557ce31caadfc4",
            Sha256Binary32(state.CohortAges.FirstBetaProduct)
        );
        Assert.Equal(
            Sha256Binary32(state.CohortAges.FirstBetaProduct),
            Sha256Binary32(state.CohortAges.SecondBetaProduct)
        );
        Assert.Equal(533, state.CohortAges.FirstBetaProduct.Length);
        Assert.Equal(0UL, state.CohortAges.UpdateCount);
    }

    /// <summary>Verifies output bias does not change the age-vector denominator.</summary>
    /// <param name="outputBias">Whether the optional bias is present.</param>
    [Theory]
    [InlineData(false, Label = "without-output-bias")]
    [InlineData(true, Label = "with-output-bias")]
    public void ShouldKeepCohortCountWhenOutputBiasPresenceChanges(bool outputBias)
    {
        // Given: The same graph dimensions with either output-bias branch
        ModelConfiguration model = ModelConfiguration(
            inputWidth: 2,
            modelWidth: 2,
            intermediateWidth: 3,
            outputWidth: 2,
            outputBias: outputBias
        );

        // When: Fresh AdamW32 state is created
        OptimizerState state = OptimizerStateFactory.Create(
            OptimizerConfiguration(OptimizerVariant.AdamW32),
            ParameterShapePlan.Create(model),
            new OptimizerParameterSourceAdapter(Registry(model))
        );

        // Then: Both branches retain C=11 and differ only in payload inventory count
        Assert.Equal(11, state.CohortAges.FirstBetaProduct.Length);
        Assert.Equal(outputBias ? 8 : 7, state.Payload.Count);
    }

    private static void AssertAllOne(ReadOnlySpan<float> values)
    {
        foreach (float value in values)
        {
            Assert.Equal(unchecked((int)0x3F800000), BitConverter.SingleToInt32Bits(value));
        }
    }

    private static void AssertPositiveZero(ReadOnlySpan<float> values)
    {
        foreach (float value in values)
        {
            Assert.Equal(0, BitConverter.SingleToInt32Bits(value));
        }
    }

    private static ModelConfiguration ModelConfiguration(
        int inputWidth,
        int modelWidth,
        int intermediateWidth,
        int outputWidth,
        bool outputBias
    )
    {
        return new ModelConfiguration(
            inputWidth,
            modelWidth,
            intermediateWidth,
            blockCount: 1,
            outputWidth,
            outputBias,
            rmsEpsilon: 1.0E-6
        );
    }

    private static OptimizerConfiguration OptimizerConfiguration(OptimizerVariant variant)
    {
        return new OptimizerConfiguration(
            variant,
            learningRate: 0.01,
            betaOne: 0.9,
            betaTwo: 0.99,
            optimizerEpsilon: 1.0E-8,
            weightDecay: 0.1,
            new OptimizerVariantPayload()
        );
    }

    private static ParameterRegistry Registry(ModelConfiguration configuration)
    {
        CandidateFixture fixture = ParameterRegistryTestData.Candidates(configuration);
        return ParameterRegistry.CreateInitial(configuration, fixture.Candidates);
    }

    private static string Sha256(ReadOnlySpan<byte> values)
    {
        return Convert.ToHexString(SHA256.HashData(values)).ToLowerInvariant();
    }

    private static string Sha256Binary32(ReadOnlySpan<float> values)
    {
        return Sha256(OptimizerStateRecordPayload.EncodeBinary32(values));
    }
}
