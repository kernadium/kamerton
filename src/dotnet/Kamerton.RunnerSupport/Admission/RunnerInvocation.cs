using System;
using Kamerton.SnapshotArtifacts;

namespace Kamerton.RunnerSupport.Admission;

/// <summary>Validated shell-free invocation supplied by an engine executable bootstrap.</summary>
internal sealed record RunnerInvocation(string Verb, string RequestPath, string ReportPath)
{
    internal SnapshotSourceContext? SourceContext { get; init; }

    internal static RunnerInvocation Parse(ReadOnlySpan<string> arguments, IOrdinaryVerbRegistry verbs)
    {
        ArgumentNullException.ThrowIfNull(verbs);
        RunnerRequestMechanics.RequireInvocation(arguments, verbs.IsOrdinaryVerb);
        return new RunnerInvocation(Verb: arguments[0], RequestPath: arguments[2], ReportPath: arguments[4])
        {
            SourceContext = SnapshotSourceContext.Capture(),
        };
    }
}
