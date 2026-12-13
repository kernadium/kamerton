using Kamerton.Contracts.Semantics;
using Kamerton.TensorPack;
using Xunit;

namespace Kamerton.Educational.Tests.TensorPack;

/// <summary>Verifies verified TensorPack staging is independently composable with publication.</summary>
public sealed class WhenTensorPackIsStagedWithoutPublication
{
    /// <summary>Verifies successful staging returns its authenticated identity but does not publish.</summary>
    [Fact]
    public void ShouldLeaveVerifiedStagePrivateWhenCallerControlsPublication()
    {
        // Given: A caller-owned private stage and canonical streaming record source
        using InMemoryTensorPackStagedDestination destination = new(corruptReopenedBytes: false);
        TensorPackResourceBudget budget = new(1UL << 20, 1, 3);

        // When: TensorPack emission and its independent reread complete
        TensorPackWriteResult result = TensorPackCodec.StageTensorPack(destination, [Record("a", [1, 2, 3])], budget);

        // Then: The verified stage remains private until the caller composes publication
        Assert.False(destination.Published);
        Assert.False(destination.Aborted);
        Assert.Equal(1, destination.ReopenCount);
        Assert.Equal(result.ByteCount, checked((ulong)destination.StagedBytes.Length));
        Assert.Equal(result.Sha256, TensorPackCodec.HashTensorPack(destination.StagedBytes));

        destination.PublishCreateOnce(result);
        Assert.True(destination.Published);
    }

    /// <summary>Verifies late reread corruption aborts the private stage without publication.</summary>
    [Fact]
    public void ShouldAbortUnpublishedStageWhenIndependentRereadFails()
    {
        // Given: A private destination that corrupts only the independently reopened bytes
        using InMemoryTensorPackStagedDestination destination = new(corruptReopenedBytes: true);
        TensorPackResourceBudget budget = new(1UL << 20, 1, 3);

        // When: Complete-file verification observes the late corruption
        void Stage()
        {
            _ = TensorPackCodec.StageTensorPack(destination, [Record("a", [1, 2, 3])], budget);
        }

        // Then: No publication occurs and the private stage is discarded
        Assert.Throws<TensorPackFormatException>(Stage);
        Assert.False(destination.Published);
        Assert.True(destination.Aborted);
        Assert.Empty(destination.PublishedBytes);
    }

    private static TensorPackRecord Record(string name, byte[] payload)
    {
        return new TensorPackRecord(name, ElementDType.Unsigned8, [checked((ulong)payload.Length)], payload);
    }
}
