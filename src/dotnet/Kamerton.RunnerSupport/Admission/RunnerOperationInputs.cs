using System;
using Kamerton.Contracts.V1;

namespace Kamerton.RunnerSupport.Admission;

/// <summary>Owned immutable UTF-8 input for bounded protocol request parsing.</summary>
internal sealed class RunnerParseRequestInput
{
    private readonly byte[] utf8Json;

    internal RunnerParseRequestInput(ReadOnlySpan<byte> utf8Json)
    {
        if (utf8Json.IsEmpty || utf8Json.Length > RunnerRequestMechanics.MaximumRequestByteCount)
        {
            throw new ArgumentException(
                "Runner request bytes must be nonempty and within the request resource bound.",
                nameof(utf8Json)
            );
        }

        this.utf8Json = utf8Json.ToArray();
    }

    internal ReadOnlySpan<byte> Utf8Json => utf8Json;
}

/// <summary>Typed aggregate input for create-once artifact and report publication.</summary>
internal sealed record RunnerPublishArtifactsRequest(ArtifactPublicationPlan PublicationPlan, EngineReport Report);

/// <summary>Unit result proving a void runner operation returned normally.</summary>
internal enum RunnerOperationCompletion
{
    Completed,
}
