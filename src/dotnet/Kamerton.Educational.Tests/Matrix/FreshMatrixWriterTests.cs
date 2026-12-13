using System;
using System.Numerics;
using Kamerton.Contracts.Semantics;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Kernels;
using Kamerton.Educational.Kernels.NumericKernel;
using Xunit;

namespace Kamerton.Educational.Tests.Matrix;

/// <summary>Verifies the approved output-writer probe's ownership and coordinate corrections.</summary>
public sealed class WhenFreshMatrixWriterPublishes
{
    /// <summary>Verifies every alias loses write and publication permission together.</summary>
    [Theory]
    [InlineData(false, Label = "write_after_publication")]
    [InlineData(true, Label = "publish_after_publication")]
    public void ShouldRefuseCopiedWriterWhenOutputWasPublished(bool publishAgain)
    {
        // Given: Two scoped writer copies share the same fresh output owner.
        FreshMatrixWriter<float, Binary32KernelStorage> writer = FreshMatrixWriter<
            float,
            Binary32KernelStorage
        >.Allocate(1, 2, "writer result");
        FreshMatrixWriter<float, Binary32KernelStorage> alias = writer;
        writer.Store(0, 0, 3.0F);
        writer.Store(0, 1, 7.0F);
        TensorView published = writer.Admit();
        Exception? refusal = null;

        // When: The old alias tries to write or publish the already-admitted storage.
        try
        {
            if (publishAgain)
            {
                _ = alias.Admit();
            }
            else
            {
                alias.Store(0, 0, 99.0F);
            }
        }
        catch (InvalidOperationException error)
        {
            refusal = error;
        }

        // Then: Shared invalidation refuses both operations and preserves published bytes.
        Assert.IsType<InvalidOperationException>(refusal);
        Assert.Equal([3.0F, 7.0F], published.GetReadOnlyStorage<float>().ToArray());
    }

    /// <summary>Verifies bounds on each coordinate before flattened indexing.</summary>
    [Theory]
    [InlineData(0UL, 2UL, "column", Label = "column_spills_into_next_row")]
    [InlineData(2UL, 0UL, "row", Label = "row_past_extent")]
    [InlineData(ulong.MaxValue, 0UL, "row", Label = "maximum_row")]
    [InlineData(0UL, ulong.MaxValue, "column", Label = "maximum_column")]
    public void ShouldRefuseInvalidCoordinateWhenFlattenedIndexCouldAliasAnotherRow(
        ulong row,
        ulong column,
        string coordinate
    )
    {
        // Given: A two-by-two output with independently bounded row and column coordinates.
        FreshMatrixWriter<float, Binary32KernelStorage> writer = FreshMatrixWriter<
            float,
            Binary32KernelStorage
        >.Allocate(2, 2, "writer result");
        ArgumentOutOfRangeException? refusal = null;

        // When: A coordinate outside its logical dimension is submitted.
        try
        {
            writer.Store(row, column, 99.0F);
        }
        catch (ArgumentOutOfRangeException error)
        {
            refusal = error;
        }

        // Then: No adjacent row or any other storage word was changed.
        Assert.NotNull(refusal);
        Assert.Equal(coordinate, refusal.ParamName);
        Assert.Equal([0.0F, 0.0F, 0.0F, 0.0F], writer.Admit().GetReadOnlyStorage<float>().ToArray());
    }

    /// <summary>Verifies the existing BF16 store rule remains the sole rounding boundary.</summary>
    [Fact]
    public void ShouldPreserveTypedBFloat16StoreWhenFreshOutputIsPublished()
    {
        // Given: An exact halfway value whose even BF16 result is one.
        FreshMatrixWriter<BFloat16, BFloat16KernelStorage> writer = FreshMatrixWriter<
            BFloat16,
            BFloat16KernelStorage
        >.Allocate(1, 1, "writer result");
        float halfway = BitConverter.UInt32BitsToSingle(0x3F80_8000);

        // When: The kernel-owned writer stores once and publishes the typed output.
        writer.Store(0, 0, halfway);
        TensorView result = writer.Admit();

        // Then: The prescribed round-to-nearest-even BF16 word and shape are unchanged.
        Assert.Equal(ElementDType.BFloat16, result.ElementDType);
        Assert.Equal(new TensorShape([1, 1]), result.Shape);
        Assert.Equal(0x3F80, BitConverter.BFloat16ToUInt16Bits(result.GetReadOnlyStorage<BFloat16>()[0]));
    }
}
