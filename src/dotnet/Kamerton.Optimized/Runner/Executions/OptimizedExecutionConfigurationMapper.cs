using System;
using Kamerton.Contracts.V1;
using Kamerton.Optimized.Configuration;

namespace Kamerton.Optimized.Runner.Executions;

/// <summary>Validates and owns dotnet_optimized's exact requested-to-resolved execution identity.</summary>
internal static class OptimizedExecutionConfigurationMapper
{
    internal static ExecutionConfiguration FromProtocol(ExecutionConfiguration requested)
    {
        ArgumentNullException.ThrowIfNull(requested);
        TrainingRecipeDtype.RequireAllowed(requested);
        return ExecutionConfigurations.Contains(requested)
            ? requested
            : throw new ArgumentException("requested_execution is not the exact dotnet_optimized execution identity.");
    }

    internal static ExecutionConfiguration ToProtocol(ExecutionConfiguration execution)
    {
        ArgumentNullException.ThrowIfNull(execution);
        return ExecutionConfigurations.Contains(execution)
            ? execution
            : throw new ArgumentException(
                "Resolved execution is not the exact dotnet_optimized execution identity.",
                nameof(execution)
            );
    }

    internal static bool TryResolve(ExecutionConfiguration requested, out ExecutionConfiguration? resolved)
    {
        ArgumentNullException.ThrowIfNull(requested);
        resolved = ExecutionConfigurations.Find(requested.ConfigurationId);
        return resolved is not null;
    }
}
