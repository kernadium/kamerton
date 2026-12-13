using System.Collections.Generic;
using Kamerton.DataTypes;
using Kamerton.SnapshotArtifacts.Selftest;

namespace Kamerton.Educational.Runner;

/// <summary>Binds the shared packed-word encoder to this engine's consumed scalar conversion leaf.</summary>
internal static class ScalarSelftestExecution
{
    internal static byte[] Execute(IReadOnlyList<ScalarSelftestVector> vectors)
    {
        return SelftestCommonOutputs.Scalar(
            vectors,
            ScalarConversionArithmetic.ToBFloat16Bits,
            ScalarConversionArithmetic.ToBinary32Bits
        );
    }
}
