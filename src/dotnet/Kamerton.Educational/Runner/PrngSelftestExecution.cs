using System.Collections.Generic;
using Kamerton.Educational.Runner.Strict;
using Kamerton.RandomNumberGeneration;
using Kamerton.SnapshotArtifacts.Selftest;

namespace Kamerton.Educational.Runner;

/// <summary>Binds common word encoding to the consumed permutation and engine-owned provider admission.</summary>
internal static class PrngSelftestExecution
{
    internal static byte[] ExecutePermutation(IReadOnlyList<PermutationSelftestVector> vectors)
    {
        return SelftestCommonOutputs.Permutation(vectors, vector =>
        {
            PhiloxWords words = Philox4x32.Generate(
                new PhiloxCounter(vector.CounterZero, vector.CounterOne, vector.CounterTwo, vector.CounterThree),
                new PhiloxKey(vector.KeyZero, vector.KeyOne)
            );
            return [words.WordAt(0), words.WordAt(1), words.WordAt(2), words.WordAt(3)];
        });
    }

    internal static byte[] ExecuteNormal(
        IReadOnlyList<NormalSelftestVector> vectors,
        System.Action? numericalStarted = null
    )
    {
        INormalMath normalMath = StrictNormalMathProviderAdmission.AssessExecutionEnvironment().AdmitProvider();
        numericalStarted?.Invoke();
        return SelftestCommonOutputs.Normal(vectors, vector =>
            NormalWordPairConversion.Convert(vector.FirstWord, vector.SecondWord, normalMath)
        );
    }
}
