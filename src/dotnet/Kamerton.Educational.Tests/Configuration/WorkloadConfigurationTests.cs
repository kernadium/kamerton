using System;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.Tests.Executions;
using Xunit;

namespace Kamerton.Educational.Tests.Configuration;

/// <summary>Verifies explicit workload and initialization values do not become model fields.</summary>
public sealed class WhenWorkloadAndInitializationAreSeparated
{
    /// <summary>Verifies prediction and both loss-bearing workloads retain exact values.</summary>
    [Theory]
    [InlineData(null, null, Label = "prediction")]
    [InlineData(LossIdentity.MeanSquaredError, "mean_squared_error", Label = "mse")]
    [InlineData(LossIdentity.SoftmaxCrossEntropy, "softmax_cross_entropy", Label = "cross-entropy")]
    public void ShouldRetainExactWorkloadWhenBatchAndLossAreValid(LossIdentity? loss, string? expected)
    {
        // Given: An explicit positive batch and independently optional loss identity.
        const int BatchSize = 13;

        // When: The immutable workload is constructed twice.
        WorkloadConfiguration workload = new(BatchSize, loss);
        WorkloadConfiguration equal = new(BatchSize, loss);

        // Then: Values and equality preserve the requested prediction/loss distinction.
        Assert.Equal(BatchSize, workload.BatchSize);
        Assert.Equal(
            expected,
            workload.LossIdentity is null ? null : LossIdentityContract.GetId(workload.LossIdentity.Value)
        );
        Assert.Equal(workload, equal);
        Assert.Equal(workload.GetHashCode(), equal.GetHashCode());
        Assert.NotEqual(workload, new WorkloadConfiguration(BatchSize + 1, loss));
    }

    /// <summary>Preserves the required positive batch domain outside the model.</summary>
    [Theory]
    [InlineData(0, Label = "zero")]
    [InlineData(-1, Label = "negative")]
    public void ShouldRejectBatchWhenItIsNotPositive(int batchSize)
    {
        // Given: A nonpositive explicit workload batch.
        // When: Workload admission runs.
        ArgumentOutOfRangeException error = Assert.Throws<ArgumentOutOfRangeException>(() =>
            new WorkloadConfiguration(batchSize, null)
        );

        // Then: No invalid workload escapes and the supplied field is identified.
        Assert.Equal("batchSize", error.ParamName);
    }

    /// <summary>Preserves the closed loss-domain refusal after moving it out of the model.</summary>
    [Fact]
    public void ShouldRejectValueWhenLossIdentityIsOutsideClosedRegistry()
    {
        // Given: A forged loss identity outside the closed GRAPH-001 registry.
        LossIdentity loss = (LossIdentity)int.MaxValue;

        // When: The explicit workload is admitted.
        ModelConfigurationException error = Assert.Throws<ModelConfigurationException>(() =>
            new WorkloadConfiguration(1, loss)
        );

        // Then: The unsupported loss is refused under the existing catchable exception.
        Assert.Equal("lossIdentity", error.ParamName);
        Assert.Contains("closed GRAPH-001", error.Message, StringComparison.Ordinal);
    }

    /// <summary>Verifies native unsigned seed values are retained without floating-point conversion.</summary>
    [Theory]
    [InlineData(0UL, Label = "zero")]
    [InlineData(0xFEDC_BA98_7654_3210UL, Label = "wide-unsigned")]
    [InlineData(ulong.MaxValue, Label = "maximum")]
    public void ShouldPreserveSeedWhenInitializationInputIsExplicit(ulong seed)
    {
        // Given: An exact uint64 seed separate from model and workload.
        // When: Native initialization input is captured.
        AuthenticatedInitializationInput input = EducationalExecutionTestContext.InitializationInput(seed);

        // Then: All bits and value equality are preserved.
        Assert.Equal(seed, input.ParameterSeed);
        Assert.Equal(input, EducationalExecutionTestContext.InitializationInput(seed));
    }
}
