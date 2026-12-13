using System;
using System.IO;
using System.Linq;

namespace Kamerton.RunnerSupport.Session;

/// <summary>
/// Only the ordinary session command-line doorway; OPEN, not a second request file, supplies request authority.
/// </summary>
internal sealed record OrdinarySessionInvocation(string Verb, string RequestPath, string ReportPath)
{
    // Contract: VERB --session --report REPORT has four exact shell-free arguments.
    private const int ArgumentCount = 4;

    internal static bool IsRequested(string[] arguments)
    {
        return arguments.Contains("--session", StringComparer.Ordinal);
    }

    internal static OrdinarySessionInvocation Parse(string[] arguments)
    {
        if (
            arguments.Length != ArgumentCount
            || arguments[0] is not ("train" or "forward")
            || arguments[1] != "--session"
            || arguments[2] != "--report"
            || string.IsNullOrWhiteSpace(arguments[3])
        )
        {
            throw new ArgumentException("Usage: ENGINE train|forward --session --report REPORT.json");
        }
        // The existing working-directory anchor resolves ordinary artifact paths.
        // No bytes are read from this pathname and no file is synthesized or rewritten.
        return new OrdinarySessionInvocation(
            arguments[0],
            Path.Combine(Environment.CurrentDirectory, "request.json"),
            Path.GetFullPath(arguments[3])
        );
    }
}
