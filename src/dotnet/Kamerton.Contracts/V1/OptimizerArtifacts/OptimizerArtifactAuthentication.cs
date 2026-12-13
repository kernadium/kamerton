using System;

namespace Kamerton.Contracts.V1.OptimizerArtifacts;

/// <summary>Authenticates structural facts of already-formed optimizer artifact members.</summary>
internal static class OptimizerArtifactAuthentication
{
    internal static void RequireExactPayloadExtent(
        IOptimizerBoundedByteSource source,
        PayloadIdentity identity,
        string role
    )
    {
        ArgumentNullException.ThrowIfNull(source);
        ArgumentNullException.ThrowIfNull(identity);
        ArgumentNullException.ThrowIfNull(role);
        if (source.ByteCount != identity.ByteCount)
        {
            throw new OptimizerException($"{role} byte count mismatch.");
        }
    }
}
