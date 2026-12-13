using Xunit;

namespace Kamerton.TestSupport.Execution;

/// <summary>Runs one native execution scenario across the eight-case training matrix.</summary>
public abstract class TrainingMatrixSuite
{
    /// <summary>Executes the subclass scenario across all eight dtype, loss, and optimizer combinations.</summary>
    [Theory]
    [InlineData(false, false, false, Label = "fp32-mse-adamw32")]
    [InlineData(false, false, true, Label = "fp32-mse-q8")]
    [InlineData(false, true, false, Label = "fp32-ce-adamw32")]
    [InlineData(false, true, true, Label = "fp32-ce-q8")]
    [InlineData(true, false, false, Label = "bf16-mse-adamw32")]
    [InlineData(true, false, true, Label = "bf16-mse-q8")]
    [InlineData(true, true, false, Label = "bf16-ce-adamw32")]
    [InlineData(true, true, true, Label = "bf16-ce-q8")]
    public void ShouldPreserveTrainingSemanticsWhenMatrixCombinationExecutes(
        bool bfloat16,
        bool crossEntropy,
        bool hybrid
    )
    {
        // Given: One dtype, loss, and optimizer combination from the eight-case training matrix.
        // When: The subclass runs its native training scenario for that combination.
        // Then: All scenario-specific equivalence and provenance invariants hold.
        AssertTrainingMatrixCase(bfloat16, crossEntropy, hybrid);
    }

    /// <summary>Runs the subclass assertions for one training-matrix combination.</summary>
    protected abstract void AssertTrainingMatrixCase(bool bfloat16, bool crossEntropy, bool hybrid);
}
