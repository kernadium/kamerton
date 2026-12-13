using System;
using System.Collections.Generic;
using System.Security.Cryptography;
using Kamerton.DataTypes;
using Kamerton.SnapshotArtifacts.Selftest;
using Xunit;

namespace Kamerton.Educational.Tests.Selftest;

/// <summary>Executes the retained scalar route subset without importing another engine's math.</summary>
public sealed class ScalarSelftestExecutionTests
{
    /// <summary>Both direct-RNE routes retain UTF-8 route order and vector order.</summary>
    [Fact]
    public void ShouldEmitExactDestinationWordsWhenRetainedScalarFixtureExecutes()
    {
        // Given: the authenticated shared scalar fixture and independently retained output digest
        RetainedSelftestArtifact input = SelftestFixtureInventory.Current.ReadCommonInput(
            "dtype_scalar_conversion_kat"
        );
        IReadOnlyList<ScalarSelftestVector> vectors = ScalarSelftestInputs.Read(
            input.CopyBytes(),
            input.Identity.Sha256
        );

        // When: the dtype leaf converts source bits, never reading retained answer words
        byte[] observed = SelftestCommonOutputs.Scalar(
            vectors,
            ScalarConversionArithmetic.ToBFloat16Bits,
            ScalarConversionArithmetic.ToBinary32Bits
        );

        // Then: all twenty-nine inputs produce the exact eighty-eight-byte retained destination sequence
        Assert.Equal(29, vectors.Count);
        Assert.Equal(88, observed.Length);
        Assert.Equal(
            "1e98f67577c9d88ca2fec34b71cf1dc2c16eb254bec8f6771a219208434009c8",
            Convert.ToHexStringLower(SHA256.HashData(observed))
        );
    }

    /// <summary>Empty work cannot become a scalar passing output.</summary>
    [Fact]
    public void ShouldRejectExecutionWhenScalarInventoryIsEmpty()
    {
        // Given: no scalar work to execute
        ScalarSelftestVector[] inputs = [];

        // When: the numerical executor receives an empty inventory
        void Execute()
        {
            SelftestCommonOutputs.Scalar(
                inputs,
                ScalarConversionArithmetic.ToBFloat16Bits,
                ScalarConversionArithmetic.ToBinary32Bits
            );
        }

        // Then: it rejects instead of publishing a zero-comparison result
        Assert.Throws<ArgumentException>(Execute);
    }
}
