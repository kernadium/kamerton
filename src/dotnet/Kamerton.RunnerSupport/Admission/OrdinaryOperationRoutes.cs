using System;
using System.Collections.Generic;

namespace Kamerton.RunnerSupport.Admission;

/// <summary>Protocol route lookup over the closed PROTOCOL-001 ordinary verb set for one engine.</summary>
internal sealed class OrdinaryOperationRoutes : IOrdinaryVerbRegistry
{
    private static readonly string[] ProtocolVerbs =
    [
        "apply-optimizer",
        "backward",
        "backward-from-cache",
        "capabilities",
        "dump-activations",
        "forward",
        "init",
        "inspect",
        "reset-neurons",
        "selftest",
        "train",
        "train-step",
    ];

    private readonly Dictionary<string, string> routesByVerb;
    private readonly HashSet<string> registeredFailureRoutes;
    private readonly HashSet<string> unimplementedRoutes;

    internal OrdinaryOperationRoutes(
        string engineId,
        IEnumerable<string> implementedVerbs,
        IEnumerable<string>? excludedFailureVerbs = null
    )
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(engineId);
        ArgumentNullException.ThrowIfNull(implementedVerbs);
        HashSet<string> implemented = new(implementedVerbs, StringComparer.Ordinal);
        HashSet<string> excludedFailure = excludedFailureVerbs is null
            ? [with(StringComparer.Ordinal)]
            : new(excludedFailureVerbs, StringComparer.Ordinal);
        routesByVerb = new Dictionary<string, string>(ProtocolVerbs.Length, StringComparer.Ordinal);
        registeredFailureRoutes = [with(StringComparer.Ordinal)];
        unimplementedRoutes = [with(StringComparer.Ordinal)];
        foreach (string verb in ProtocolVerbs)
        {
            string route = $"{engineId}.{verb}";
            routesByVerb[verb] = route;
            if (!excludedFailure.Contains(verb))
            {
                registeredFailureRoutes.Add(route);
            }

            if (!implemented.Contains(verb))
            {
                unimplementedRoutes.Add(route);
            }
        }
    }

    public bool IsOrdinaryVerb(string? verb)
    {
        return verb is not null && routesByVerb.ContainsKey(verb);
    }

    internal string RouteForVerb(string verb)
    {
        return routesByVerb.TryGetValue(verb, out string? route)
            ? route
            : throw new ArgumentException("The ordinary operation verb is not registered.", nameof(verb));
    }

    internal bool IsRouteForVerb(string verb, string? route)
    {
        return route is not null
            && routesByVerb.TryGetValue(verb, out string? expectedRoute)
            && string.Equals(route, expectedRoute, StringComparison.Ordinal);
    }

    internal bool IsRegisteredFailureRouteForVerb(string verb, string? route)
    {
        return route is not null
            && routesByVerb.TryGetValue(verb, out string? expectedRoute)
            && registeredFailureRoutes.Contains(expectedRoute)
            && string.Equals(route, expectedRoute, StringComparison.Ordinal);
    }

    internal bool IsUnimplementedVerb(string? verb)
    {
        return verb is not null
            && routesByVerb.TryGetValue(verb, out string? route)
            && registeredFailureRoutes.Contains(route)
            && unimplementedRoutes.Contains(route);
    }
}
