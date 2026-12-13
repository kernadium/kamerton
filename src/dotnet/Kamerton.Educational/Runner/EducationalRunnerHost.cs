using System;

namespace Kamerton.Educational.Runner;

/// <summary>The single public host entry consumed by the executable bootstrap assembly.</summary>
public static class EducationalRunnerHost
{
    /// <summary>Executes one shell-free engine invocation and returns its protocol exit code.</summary>
    /// <param name="arguments">The exact process arguments after the executable name.</param>
    /// <returns>The closed protocol process exit code.</returns>
    public static int Run(string[] arguments)
    {
        ArgumentNullException.ThrowIfNull(arguments);
        return RunnerApplication.Run(arguments);
    }
}
