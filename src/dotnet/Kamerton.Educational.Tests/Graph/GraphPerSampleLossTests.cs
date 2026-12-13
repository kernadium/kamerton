using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Engine;
using Kamerton.Educational.Engine.Graph;
using Kamerton.Educational.Tests.Tensor.View;
using Xunit;
using static Kamerton.Educational.Tests.Tensor.View.KernelTestInputs;

namespace Kamerton.Educational.Tests.Graph;

/// <summary>
/// Selected loss evidence comes from the same stored operands and does not change ordinary loss/gradient bytes.
/// </summary>
public sealed class GraphPerSampleLossTests
{
    /// <summary>MSE row terms use the very same execution-rounded target as the scalar and output derivative.</summary>
    [Theory]
    [InlineData(false, Label = "fp32-target")]
    [InlineData(true, Label = "bf16-rounded-target")]
    public void ShouldUseStoredTargetWhenPerSampleMeanSquaredLossIsSelected(bool bfloat16)
    {
        // Given: Targets which become exactly one/two in BF16, but retain their fractional parts in FP32.
        WorkloadConfiguration workload = new(2, LossIdentity.MeanSquaredError);
        TensorView output = bfloat16 ? BFloat16Tensor([0F, 0F, 0F, 0F], 2, 2) : Binary32([0F, 0F, 0F, 0F], 2, 2);
        TensorView target = Binary32([1.003F, -1.003F, 2.003F, -2.003F], 2, 2);
        ValidatedExecutionConfiguration execution = bfloat16 ? BFloat16Execution() : Binary32Execution();

        // When: Only one otherwise equivalent loss/backward invocation retains row losses.
        GraphLossBackwardResult ordinary = Loss.From(workload).Evaluate(output, target, execution);
        GraphLossBackwardResult captured = Loss.From(workload)
            .Evaluate(output, target, execution, capturePerSampleLosses: true);

        // Then: The explicit FP32 row vector has the literal expected means and does not alter scalar or gradient bits.
        Assert.Null(ordinary.PerSampleLosses);
        TensorView rows = Assert.IsType<TensorView>(captured.PerSampleLosses);
        Assert.Equal(ElementDType.Binary32, rows.ElementDType);
        Assert.Equal(new TensorShape([2]), rows.Shape);
        float first = bfloat16 ? 1F : 1.003F;
        float second = bfloat16 ? 2F : 2.003F;
        Assert.Equal([first * first, second * second], rows.GetReadOnlyStorage<float>().ToArray());
        TensorBitAssertions.Equal(ordinary.Loss, captured.Loss);
        TensorBitAssertions.Equal(ordinary.OutputGradient, captured.OutputGradient);
        Assert.NotEqual(rows.StorageIdentity, captured.Loss.StorageIdentity);
    }
}
