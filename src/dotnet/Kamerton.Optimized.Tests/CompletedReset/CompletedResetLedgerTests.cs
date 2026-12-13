using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;
using Xunit;

namespace Kamerton.Optimized.Tests.CompletedReset;

/// <summary>Closes sparse multi-block ledger merge and authenticated refusal boundaries.</summary>
public sealed class CompletedResetLedgerTests
{
    /// <summary>Proves a real two-block q8 reset preserves and merges every sparse row.</summary>
    [Fact]
    public void ShouldMergeSparseLedgerWhenExistingAndNewCoordinatesReset()
    {
        // Given: Prior-only, selected-existing, selected-new, and second-block coordinates.
        CompletedResetValidationScenario scenario = CompletedResetValidationTestContext.CreateHybridTwoBlock();
        CompletedResetStateSnapshot before = scenario.Request.Before.CaptureAuthenticated();
        CompletedResetStateSnapshot after = scenario.Request.After.CaptureAuthenticated();

        // When: Validation independently authenticates the sparse two-pointer ledger advance.
        CompletedResetValidation receipt = CompletedResetValidationOperation.ValidateCompletedReset(scenario.Request);

        // Then: Equal coordinates advance, new coordinates start at one, and others persist.
        Assert.Equal([(0, 0, 1), (0, 1, 2), (1, 3, 1)], Rows(before));
        Assert.Equal([(0, 0, 1), (0, 1, 3), (1, 2, 1), (1, 3, 1)], Rows(after));
        Assert.Equal([new NeuronCoordinate(0, 1), new NeuronCoordinate(1, 2)], Selections(after));
        Assert.Equal(2, receipt.ValidatedSelectionCount);
        Assert.Equal(OptimizerVariant.HybridBlockwiseAdamW8Bit, scenario.Candidate.OptimizerState.OptimizerVariant);
    }

    /// <summary>Proves reauthenticated adjacent ledger images reach the semantic merge rule.</summary>
    [Theory]
    [InlineData("prior-only-post", Label = "prior-only-post")]
    [InlineData("new-post-generation", Label = "new-post-generation")]
    [InlineData("existing-post-not-advanced", Label = "existing-post-not-advanced")]
    [InlineData("pre-generation-ceiling", Label = "pre-generation-ceiling")]
    public void ShouldRefuseLedgerAdvanceWhenReencodedGenerationIsAdjacent(string mutation)
    {
        // Given: Canonical ledger and event bytes rehashed after one generation mutation.
        CompletedResetValidationRequest request = CompletedResetLedgerTestData.CreateRequest(mutation);

        // When: Completed-reset validation reaches the sparse ledger merge itself.
        DiagnosticException error = Assert.Throws<DiagnosticException>(() =>
            CompletedResetValidationOperation.ValidateCompletedReset(request)
        );

        // Then: Authentication succeeds and the exact ledger-advance rule refuses the image.
        Assert.Equal(CompletedResetValidationRule.LedgerAdvance, error.CompletedResetRule);
    }

    private static (int Block, int Intermediate, int Generation)[] Rows(CompletedResetStateSnapshot snapshot)
    {
        (int Block, int Intermediate, int Generation)[] rows = new (int Block, int Intermediate, int Generation)[
            snapshot.Ledger.Entries.Count
        ];
        for (int index = 0; index < rows.Length; index++)
        {
            CompletedResetLedgerEntrySnapshot entry = snapshot.Ledger.Entries[index];
            rows[index] = (entry.BlockNumber, entry.IntermediateIndex, entry.ResetGeneration);
        }

        return rows;
    }

    private static NeuronCoordinate[] Selections(CompletedResetStateSnapshot snapshot)
    {
        NeuronCoordinate[] coordinates = new NeuronCoordinate[snapshot.LastResetEvent!.SelectedSlices.Count];
        for (int index = 0; index < coordinates.Length; index++)
        {
            CompletedResetEventSliceSnapshot slice = snapshot.LastResetEvent.SelectedSlices[index];
            coordinates[index] = new NeuronCoordinate(slice.BlockNumber, slice.IntermediateIndex);
        }

        return coordinates;
    }
}
