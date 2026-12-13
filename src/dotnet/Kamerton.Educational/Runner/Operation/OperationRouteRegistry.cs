using Kamerton.RunnerSupport.Admission;

namespace Kamerton.Educational.Runner.Operation;

/// <summary>Exact operation routes currently reachable inside this implementation.</summary>
internal static class OperationRouteRegistry
{
    private static readonly OrdinaryOperationRoutes Routes = new(
        "dotnet_educational",
        [
            "capabilities",
            "init",
            "forward",
            "backward",
            "backward-from-cache",
            "apply-optimizer",
            "reset-neurons",
            "train-step",
            "train",
            "dump-activations",
        ],
        ["init"]
    );

    internal static IOrdinaryVerbRegistry Verbs => Routes;

    internal static bool IsOrdinaryVerb(string? verb) => Routes.IsOrdinaryVerb(verb);

    internal static string RouteForVerb(string verb) => Routes.RouteForVerb(verb);

    internal static bool IsRegisteredForVerb(string verb, string? route) =>
        Routes.IsRegisteredFailureRouteForVerb(verb, route);

    internal static bool IsUnimplementedVerb(string? verb) => Routes.IsUnimplementedVerb(verb);
}
