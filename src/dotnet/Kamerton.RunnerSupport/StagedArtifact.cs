using System;

namespace Kamerton.RunnerSupport;

/// <summary>Opaque store-owned identity for one verified staged artifact.</summary>
internal sealed class StagedArtifact
{
    internal StagedArtifact(object storeIdentity, object storeState, string destination, ulong byteCount, string sha256)
    {
        StoreIdentity = storeIdentity ?? throw new ArgumentNullException(nameof(storeIdentity));
        StoreState = storeState ?? throw new ArgumentNullException(nameof(storeState));
        Destination = destination ?? throw new ArgumentNullException(nameof(destination));
        ByteCount = byteCount;
        Sha256 = sha256 ?? throw new ArgumentNullException(nameof(sha256));
    }

    internal string Destination { get; }

    internal ulong ByteCount { get; }

    internal string Sha256 { get; }

    internal object StoreIdentity { get; }

    internal object StoreState { get; }
}

/// <summary>Observable result of idempotent staged-artifact removal.</summary>
internal enum StagedArtifactDeleteResult
{
    AlreadyAbsent,
    StagedRemoved,
    PublishedRemoved,
}
