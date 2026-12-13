using System;
using System.Collections.Generic;
using Kamerton.SnapshotArtifacts.Selftest;
using Xunit;

namespace Kamerton.TestSupport.Selftest;

/// <summary>
/// Retained common PRNG test inputs and exact assertions; engine invocation remains with each caller.
/// </summary>
internal static class PrngSelftestAssertions
{
    internal static void RunPermutationKat(Func<IReadOnlyList<PermutationSelftestVector>, byte[]> execute)
    {
        (IReadOnlyList<PermutationSelftestVector> vectors, byte[] expected) = ReadPermutation();
        byte[] observed = execute(vectors);
        AssertPermutation(vectors.Count, expected, observed);
    }

    internal static void RunNormalKat(Func<IReadOnlyList<NormalSelftestVector>, Action?, byte[]> execute)
    {
        (IReadOnlyList<NormalSelftestVector> vectors, byte[] expected) = ReadNormal();
        byte[] observed = execute(vectors, null);
        AssertNormal(vectors.Count, expected, observed);
    }

    internal static (IReadOnlyList<PermutationSelftestVector> Vectors, byte[] Expected) ReadPermutation()
    {
        RetainedSelftestArtifact input = SelftestFixtureInventory.Current.ReadCommonInput("random_permutation_kat");
        IReadOnlyList<PermutationSelftestVector> vectors = PrngSelftestInputs.ReadPermutation(
            input.CopyBytes(),
            input.Identity.Sha256
        );
        byte[] expected = Convert.FromHexString(
            "d5e827668dc569e14cac57bcd8db009b6d278f400e3bc841c6c70ba2fd51546d09fe6cd1ebccfd9420e40150a16e1224"
        );
        return (vectors, expected);
    }

    internal static (IReadOnlyList<NormalSelftestVector> Vectors, byte[] Expected) ReadNormal()
    {
        RetainedSelftestArtifact input = SelftestFixtureInventory.Current.ReadCommonInput("normal_random_numbers_kat");
        IReadOnlyList<NormalSelftestVector> vectors = PrngSelftestInputs.ReadNormal(
            input.CopyBytes(),
            input.Identity.Sha256,
            SelftestFixtureInventory.Current.ReadObject
        );
        byte[] expected = Convert.FromHexString("6b2d9ebe9690873ff2540c40e78f03bf");
        return (vectors, expected);
    }

    internal static void AssertPermutation(int vectorCount, byte[] expected, byte[] observed)
    {
        Assert.Equal(3, vectorCount);
        Assert.Equal(expected, observed);
    }

    internal static void AssertNormal(int vectorCount, byte[] expected, byte[] observed)
    {
        Assert.Equal(4, vectorCount);
        Assert.Equal(expected, observed);
    }
}
