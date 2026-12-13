using System;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.DataTypes;
using Kamerton.Optimized.Optimizer.Cohort;
using Kamerton.Optimized.Optimizer.Q8;
using Kamerton.OptimizerSupport;
using Xunit;
using static Kamerton.Optimized.Tests.Optimizer.OptimizerFacadeTestContext;

namespace Kamerton.Optimized.Tests.Optimizer;

/// <summary>Verifies q8 storage extents, eligibility, and persisted numerical admission.</summary>
public sealed class WhenOptimizedOptimizerMomentStorageIsAdmitted
{
    /// <summary>Verifies a non-full final q8 block owns its exact tensor-local extent.</summary>
    [Fact]
    public void ShouldEncodeTerminalBlockWhenQ8TensorIsNotBlockAligned()
    {
        // Given: An eligible 4,100-element matrix with a lone terminal-block endpoint.
        ParameterShapePlan plan = ParameterShapePlan.Create(Model(inputWidth: 2050));
        ParameterShapeDescriptor descriptor = plan[0];
        float[] logicalMoment = new float[checked((int)descriptor.Shape.ElementCount)];
        logicalMoment[^1] = 0.25F;

        // When: The optimized q8 codec encodes and decodes the complete logical moment.
        BlockwiseQ8MomentStorage encoded = OptimizerQ8MomentCodec.Encode(
            descriptor,
            OptimizerMomentKind.First,
            logicalMoment
        );
        float[] decoded = OptimizerQ8MomentTraversal.Decode<OptimizerQ8Binary32Arithmetic>(encoded);

        // Then: The 4-element terminal block carries its own exact endpoint and scale.
        Assert.Equal(17, encoded.Scales.Length);
        Assert.Equal(byte.MaxValue, encoded.Codes[^1]);
        Assert.Equal(Bits(0.25F), Bits(encoded.Scales[^1]));
        Assert.Equal(Bits(0.25F), Bits(decoded[^1]));
    }

    /// <summary>Verifies signed-zero and nonfinite persisted values fail independent checks.</summary>
    [Fact]
    public void ShouldRefuseInvalidValueWordsWhenOptimizerStateIsAdmitted()
    {
        // Given: Canonical q8 zero blocks and cohort products with one mutable test word.
        ParameterShapePlan plan = ParameterShapePlan.Create(Model(inputWidth: 2050));
        ParameterShapeDescriptor descriptor = plan[0];
        byte[] codes = new byte[checked((int)descriptor.Shape.ElementCount)];
        Array.Fill(codes, OptimizerQ8Codebooks.SignedZeroCode);
        float[] scales = new float[checked((int)OptimizerMomentShape.GetScaleCount(descriptor.Shape))];
        OptimizerCohortLayout layout = OptimizerCohortLayout.Create(plan);
        float[] firstProducts = new float[checked((int)layout.CohortCount)];
        float[] secondProducts = new float[firstProducts.Length];
        Array.Fill(firstProducts, 1.0F);
        Array.Fill(secondProducts, 1.0F);

        // When: Negative zero and NaN are presented at both numerical boundaries.
        scales[0] = BitConverter.UInt32BitsToSingle(0x8000_0000U);
        OptimizerException q8NegativeZero = Assert.Throws<OptimizerException>(() =>
            BlockwiseQ8MomentStorage.CreateAuthenticated(descriptor, OptimizerMomentKind.First, codes, scales)
        );
        scales[0] = float.NaN;
        Assert.Throws<NonFiniteException>(() =>
            BlockwiseQ8MomentStorage.CreateAuthenticated(descriptor, OptimizerMomentKind.First, codes, scales)
        );
        firstProducts[0] = BitConverter.UInt32BitsToSingle(0x8000_0000U);
        OptimizerException cohortNegativeZero = Assert.Throws<OptimizerException>(() =>
            UpdateCohortAgeState.CreateAuthenticated(layout.CohortCount, firstProducts, secondProducts, updateCount: 0)
        );
        firstProducts[0] = float.PositiveInfinity;
        Assert.Throws<NonFiniteException>(() =>
            UpdateCohortAgeState.CreateAuthenticated(layout.CohortCount, firstProducts, secondProducts, updateCount: 0)
        );

        // Then: Signed zero reaches the semantic error and nonfinite words reach strict refusal.
        Assert.Contains("positive zero", q8NegativeZero.Message, StringComparison.Ordinal);
        Assert.Contains("positive-zero", cohortNegativeZero.Message, StringComparison.Ordinal);
    }

    /// <summary>Verifies q8 eligibility changes only at the frozen 4,096-element threshold.</summary>
    [Fact]
    public void ShouldSelectQ8StorageWhenMatrixCrossesEligibilityThreshold()
    {
        // Given: Three otherwise-identical matrix descriptors around the q8 threshold.
        ParameterShapeDescriptor below = ParameterShapePlan.Create(Model(inputWidth: 4095, modelWidth: 1))[0];
        ParameterShapeDescriptor exact = ParameterShapePlan.Create(Model(inputWidth: 4096, modelWidth: 1))[0];
        ParameterShapeDescriptor above = ParameterShapePlan.Create(Model(inputWidth: 4097, modelWidth: 1))[0];

        // When: Hybrid storage policy classifies each authenticated descriptor.
        OptimizerMomentStorageKind belowKind = OptimizerParameterSemantics.GetMomentStorageKind(
            OptimizerVariant.HybridBlockwiseAdamW8Bit,
            below
        );
        OptimizerMomentStorageKind exactKind = OptimizerParameterSemantics.GetMomentStorageKind(
            OptimizerVariant.HybridBlockwiseAdamW8Bit,
            exact
        );
        OptimizerMomentStorageKind aboveKind = OptimizerParameterSemantics.GetMomentStorageKind(
            OptimizerVariant.HybridBlockwiseAdamW8Bit,
            above
        );

        // Then: 4,095 stays fp32 while 4,096 and 4,097 use blockwise q8.
        Assert.Equal(OptimizerMomentStorageKind.Binary32, belowKind);
        Assert.Equal(OptimizerMomentStorageKind.BlockwiseQ8, exactKind);
        Assert.Equal(OptimizerMomentStorageKind.BlockwiseQ8, aboveKind);
    }
}
