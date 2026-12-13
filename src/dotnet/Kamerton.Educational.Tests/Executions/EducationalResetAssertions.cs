using Kamerton.Educational.Runner.Training;
using Kamerton.Educational.Tests.Tensor.View;
using Xunit;
using static Kamerton.TestSupport.Optimizer.OptimizerMomentAssertions;

namespace Kamerton.Educational.Tests.Executions;

/// <summary>Complete-state comparisons for the native reset tests: parameters, moments, ledger and event.</summary>
internal static class EducationalResetAssertions
{
    internal static void AssertSnapshot(EducationalTrainingSnapshot expected, EducationalTrainingSnapshot actual)
    {
        Assert.Equal(expected.Parameters.ParameterGenerationId, actual.Parameters.ParameterGenerationId);
        for (int index = 0; index < expected.Parameters.Count; index++)
        {
            TensorBitAssertions.Equal(expected.Parameters[index].Tensor, actual.Parameters[index].Tensor);
        }

        AssertParameterMomentsAndCohorts(
            expectedPayload: expected.OptimizerState.Payload,
            actualPayload: actual.OptimizerState.Payload,
            expectedFirstBetaProduct: expected.OptimizerState.CohortAges.FirstBetaProduct,
            actualFirstBetaProduct: actual.OptimizerState.CohortAges.FirstBetaProduct,
            expectedSecondBetaProduct: expected.OptimizerState.CohortAges.SecondBetaProduct,
            actualSecondBetaProduct: actual.OptimizerState.CohortAges.SecondBetaProduct
        );
        Assert.Equal(expected.GenerationLedgerPayload.ToArray(), actual.GenerationLedgerPayload.ToArray());
        Assert.Equal(expected.LastResetEventPayload.ToArray(), actual.LastResetEventPayload.ToArray());
    }
}
