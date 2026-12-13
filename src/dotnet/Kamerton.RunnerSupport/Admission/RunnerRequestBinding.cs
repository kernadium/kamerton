using System;
using System.IO;
using Kamerton.Contracts.V1;

namespace Kamerton.RunnerSupport.Admission;

/// <summary>Engine-owned ordinary protocol verb registry queried during dispatch admission.</summary>
internal interface IOrdinaryVerbRegistry
{
    bool IsOrdinaryVerb(string? verb);
}

/// <summary>Validates ordinary invocation, publication-plan, and request-digest bindings.</summary>
internal static class RunnerRequestBinding
{
    internal static string Validate(
        RunnerInvocation invocation,
        string requestSha256,
        EngineRequest request,
        ArtifactPublicationPlan publicationPlan,
        IOrdinaryVerbRegistry verbs
    )
    {
        ArgumentNullException.ThrowIfNull(invocation);
        ArgumentNullException.ThrowIfNull(request);
        ArgumentNullException.ThrowIfNull(publicationPlan);
        ArgumentNullException.ThrowIfNull(verbs);
        if (
            !verbs.IsOrdinaryVerb(invocation.Verb)
            || !string.Equals(invocation.Verb, request.Verb, StringComparison.Ordinal)
            || !string.Equals(
                Path.GetFullPath(invocation.ReportPath),
                publicationPlan.ReportDestination,
                StringComparison.Ordinal
            )
        )
        {
            throw new ArgumentException("Runner dispatch requires one matching admitted ordinary invocation.");
        }

        ArgumentNullException.ThrowIfNull(requestSha256);
        return HexDigestFormat.IsLowerSha256(requestSha256)
            ? requestSha256
            : throw new ArgumentException(
                "Runner dispatch request identity must be lowercase SHA-256.",
                nameof(requestSha256)
            );
    }
}
