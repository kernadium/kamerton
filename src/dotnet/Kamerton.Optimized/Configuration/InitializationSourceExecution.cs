using System;
using Kamerton.Contracts.V1;

namespace Kamerton.Optimized.Configuration;

/// <summary>Validates NAMESPACE-001 source identities; it never selects or admits an executable route.</summary>
internal static class InitializationSourceExecution
{
    internal static void Validate(ExecutionConfiguration execution)
    {
        ArgumentNullException.ThrowIfNull(execution);
        ReadOnlySpan<string> identifiers =
        [
            execution.EngineId,
            execution.BackendId,
            execution.ProviderId,
            execution.ConfigurationId,
            execution.TargetId,
            execution.DeviceId,
            execution.MaterializationPermission,
        ];
        foreach (string identifier in identifiers)
        {
            RequireIdentifier(identifier);
        }

        // These are authenticated reference metadata, not dotnet_optimized compute settings. Actual execution
        // remains separately restricted by OptimizedExecutionConfigurationMapper and its catalog.
        if (
            execution.MasterDtype != "fp32"
            || execution.ComputeDtype is not ("fp16" or "bf16" or "fp32")
            || execution.StorageDtype is not ("fp16" or "bf16" or "fp32")
            || execution.AccumulationDtype is not ("fp32" or "fp64")
        )
        {
            throw new ConfigurationValidationException("Initialization source execution metadata is invalid.");
        }
    }

    private static void RequireIdentifier(string identifier)
    {
        if (string.IsNullOrEmpty(identifier) || identifier[0] is not (>= 'a' and <= 'z'))
        {
            throw new ConfigurationValidationException("Source identity must start with a lowercase ASCII letter.");
        }

        bool separator = false;
        for (int index = 1; index < identifier.Length; index++)
        {
            char character = identifier[index];
            separator = character switch
            {
                >= 'a' and <= 'z' or >= '0' and <= '9' or '_' => false,
                '.' or '-' when !separator => true,
                _ => throw new ConfigurationValidationException("Source identity contains an invalid ASCII token."),
            };
        }

        if (separator)
        {
            throw new ConfigurationValidationException("Source identity cannot end with a separator.");
        }
    }
}
