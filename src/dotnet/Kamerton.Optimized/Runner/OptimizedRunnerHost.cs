using System;

namespace Kamerton.Optimized.Runner;

/// <summary>The single public dotnet_optimized host entry consumed by its executable bootstrap assembly.</summary>
public static class OptimizedRunnerHost
{
    /// <summary>Executes one shell-free dotnet_optimized invocation and returns its protocol exit code.</summary>
    /// <param name="arguments">The exact process arguments after the executable name.</param>
    /// <returns>The closed protocol process exit code.</returns>
    public static int Run(string[] arguments)
    {
        ArgumentNullException.ThrowIfNull(arguments);
        return RunnerApplication.Run(arguments);
    }
}
