using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.OptimizerSupport;
using Kamerton.TensorPack;
using Xunit;

namespace Kamerton.Educational.Tests.Optimizer.State;

/// <summary>Verifies optimizer-state bounds remain exact without materializing huge plans.</summary>
public sealed class OptimizerStateResourceBudgetTests
{
    /// <summary>Verifies maximum GRAPH-001 depth is handled in constant retained memory.</summary>
    [Fact]
    public void ShouldDeriveClosedFormBoundsWhenPlanHasMaximumBlockCount()
    {
        // Given: The maximum admitted block count represented by one lazy parameter plan
        const int MaximumBlockCount = 100_000_000;
        ModelConfiguration model = new(
            inputWidth: 64,
            modelWidth: 64,
            intermediateWidth: 64,
            blockCount: MaximumBlockCount,
            outputWidth: 64,
            outputBias: true,
            rmsEpsilon: 1.0E-6
        );
        ParameterShapePlan plan = ParameterShapePlan.Create(model);

        // When: Both exact resource budgets are derived from the lazy repeated-block layout
        TensorPackResourceBudget adamW32 = OptimizerStateResourceBudget.Derive(plan, OptimizerVariant.AdamW32);
        TensorPackResourceBudget hybrid = OptimizerStateResourceBudget.Derive(
            plan,
            OptimizerVariant.HybridBlockwiseAdamW8Bit
        );

        // Then: Every independently derived canonical count and byte total is exact
        Assert.Equal(800_000_011U, adamW32.MaximumTensorCount);
        Assert.Equal(9_984_000_068_104UL, adamW32.MaximumTotalPayloadByteCount);
        Assert.Equal(10_086_400_069_504UL, adamW32.MaximumFileByteCount);
        Assert.Equal(1_400_000_015U, hybrid.MaximumTensorCount);
        Assert.Equal(2_649_600_019_208UL, hybrid.MaximumTotalPayloadByteCount);
        Assert.Equal(2_828_800_021_120UL, hybrid.MaximumFileByteCount);
        Assert.True(hybrid.MaximumFileByteCount < adamW32.MaximumFileByteCount);
        Assert.True(hybrid.MaximumTotalPayloadByteCount < adamW32.MaximumTotalPayloadByteCount);
    }

    /// <summary>Verifies a malformed inventory refuses before its enormous layout materializes.</summary>
    [Fact]
    public void ShouldRefuseCountInConstantWorkWhenPlanHasMaximumBlockCount()
    {
        // Given: The maximum lazy plan and a tiny malformed decoded inventory count
        ModelConfiguration model = new(
            inputWidth: 64,
            modelWidth: 64,
            intermediateWidth: 64,
            blockCount: 100_000_000,
            outputWidth: 64,
            outputBias: true,
            rmsEpsilon: 1.0E-6
        );
        ParameterShapePlan plan = ParameterShapePlan.Create(model);

        // When: Inventory admission compares the observed count with the closed-form budget
        OptimizerException error = Assert.Throws<OptimizerException>(() =>
            OptimizerRecordAdmission.RequireInventoryCount(
                new OptimizerStateRecordAdmission(plan, OptimizerVariant.HybridBlockwiseAdamW8Bit).MaximumTensorCount,
                observedCount: 0
            )
        );

        // Then: It refuses at the constant-memory preflight without creating record descriptors
        Assert.Equal("Optimizer-state TensorPack inventory is incomplete or unexpected.", error.Message);
    }

    /// <summary>Verifies legal graph bytes can still overflow the larger AdamW32 state budget.</summary>
    [Fact]
    public void ShouldRefuseUint64OverflowWhenAdamW32StateIsWiderThanGraphStorage()
    {
        // Given: A lawful lazy graph whose fp32 parameters fit uint64 but two moments do not
        ModelConfiguration model = new(
            inputWidth: int.MaxValue,
            modelWidth: 1_100_000_000,
            intermediateWidth: 1,
            blockCount: 1,
            outputWidth: 1,
            outputBias: false,
            rmsEpsilon: 1.0E-6
        );
        ParameterShapePlan plan = ParameterShapePlan.Create(model);

        // When: The constant-memory AdamW32 TensorPack budget performs checked uint64 arithmetic
        OptimizerException error = Assert.Throws<OptimizerException>(() =>
            OptimizerStateResourceBudget.Derive(plan, OptimizerVariant.AdamW32)
        );

        // Then: The impossible state refuses without materializing any parameter or moment tensor
        Assert.Equal("Optimizer-state TensorPack resource budget overflows uint64.", error.Message);
    }
}
