using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.Runner.Executions;
using Kamerton.Educational.Tests.Executions;
using Kamerton.Educational.Tests.Tensor.View;
using Xunit;

namespace Kamerton.Educational.Tests.Optimizer.Muon;

/// <summary>
/// Ordinary resident educational training executes Muon while graph compute keeps its declared dtype.
/// </summary>
public sealed class MuonExecutionTests
{
    /// <summary>Independent owners repeat exact train/apply/reset execution on both existing graph routes.</summary>
    [Theory]
    [InlineData((int)OptimizerVariant.MuonHybrid32, false, Label = "muon32-fp32")]
    [InlineData((int)OptimizerVariant.MuonHybrid32, true, Label = "muon32-bf16")]
    [InlineData((int)OptimizerVariant.MuonHybridBlockwise8Bit, false, Label = "muon8-fp32")]
    [InlineData((int)OptimizerVariant.MuonHybridBlockwise8Bit, true, Label = "muon8-bf16")]
    public void ShouldRepeatTheResidentGraphWhenBothMuonOwnersExecuteTheSameInputs(int variant, bool bfloat16)
    {
        // Given: separately initialized native owners, with no shared momentum or workspace storage.
        OptimizerConfiguration optimizer = MuonTestContext.Configuration((OptimizerVariant)variant);
        EducationalExecution first = EducationalExecutionTestContext.InitializedTraining(
            EducationalExecutionTestContext.Model(),
            EducationalExecutionTestContext.Execution(bfloat16),
            optimizer
        );
        EducationalExecution second = EducationalExecutionTestContext.InitializedTraining(
            EducationalExecutionTestContext.Model(),
            EducationalExecutionTestContext.Execution(bfloat16),
            optimizer
        );
        // When: both ordinary resident routes execute two complete steps, not serialization-based replay.
        for (int step = 0; step < 2; step++)
        {
            _ = first.TrainStep(
                EducationalExecutionTestContext.Workload(),
                EducationalExecutionTestContext.Input(),
                EducationalExecutionTestContext.Target(false),
                "muon-repeat"
            );
            _ = second.TrainStep(
                EducationalExecutionTestContext.Workload(),
                EducationalExecutionTestContext.Input(),
                EducationalExecutionTestContext.Target(false),
                "muon-repeat"
            );
        }
        // Then: exact same-route words and diagnostic counts agree without a golden or tolerance claim.
        Assert.Equal(2UL, first.Snapshot.UpdateCount);
        Assert.Equal(first.Snapshot.ParameterGenerationId, second.Snapshot.ParameterGenerationId);
        foreach (string name in first.Snapshot.Parameters.Keys)
        {
            TensorBitAssertions.Equal(first.Snapshot.Parameters[name], second.Snapshot.Parameters[name]);
        }
    }
}
