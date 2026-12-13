using Kamerton.RunnerSupport.Admission;

namespace Kamerton.Optimized.Runner;

/// <summary>dotnet_optimized-owned ordinary protocol routes accepted by its executable host.</summary>
internal static class OptimizedOperationRoutes
{
    private static readonly OrdinaryOperationRoutes Routes = new(
        "dotnet_optimized",
        [
            "capabilities",
            "init",
            "forward",
            "backward",
            "backward-from-cache",
            "train-step",
            "train",
            "reset-neurons",
            "apply-optimizer",
            "dump-activations",
        ]
    );

    internal static IOrdinaryVerbRegistry Verbs => Routes;

    internal static bool IsOrdinaryVerb(string? verb) => Routes.IsOrdinaryVerb(verb);

    internal static string RouteForVerb(string verb) => Routes.RouteForVerb(verb);

    internal static bool IsRouteForVerb(string verb, string? route) => Routes.IsRouteForVerb(verb, route);

    internal static bool IsUnimplementedVerb(string? verb) => Routes.IsUnimplementedVerb(verb);
}
