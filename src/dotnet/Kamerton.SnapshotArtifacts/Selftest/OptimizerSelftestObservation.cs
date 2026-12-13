using System;

namespace Kamerton.SnapshotArtifacts.Selftest;

/// <summary>
/// Observed serialized optimizer state and exact count; carries no comparison or conformance verdict.
/// </summary>
internal sealed record OptimizerSelftestObservation(
    uint ApplyIndex,
    ulong UpdateCount,
    SnapshotArtifactSource NumericalState,
    SnapshotArtifactSource StoredOptimizerState,
    SnapshotArtifactSource Parameters
) : IDisposable
{
    public void Dispose()
    {
        try
        {
            NumericalState.Dispose();
        }
        finally
        {
            try
            {
                StoredOptimizerState.Dispose();
            }
            finally
            {
                Parameters.Dispose();
            }
        }
    }
}
