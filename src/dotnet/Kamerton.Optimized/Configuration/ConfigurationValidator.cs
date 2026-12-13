using System;
using Kamerton.Contracts.V1;

namespace Kamerton.Optimized.Configuration;

/// <summary>Owns semantic validation for the optimized .NET configuration facade.</summary>
internal static class ConfigurationValidator
{
    internal static ConfigurationRecord Validate(ConfigurationCandidate candidate)
    {
        ValidateIdentity(candidate);
        ValidateExecution(candidate.ExecutionConfiguration);
        return Capture(candidate);
    }

    /// <summary>Validates source metadata without mistaking it for a request to execute that backend.</summary>
    internal static ConfigurationRecord ValidateInitializationSource(ConfigurationCandidate candidate)
    {
        ValidateIdentity(candidate);
        InitializationSourceExecution.Validate(candidate.ExecutionConfiguration);
        return Capture(candidate);
    }

    private static void ValidateIdentity(ConfigurationCandidate candidate)
    {
        ArgumentNullException.ThrowIfNull(candidate);
        if (!string.Equals(candidate.ContractId, ConfigurationRecord.ContractId, StringComparison.Ordinal))
        {
            throw new ConfigurationValidationException("contract_id is unsupported.");
        }

        ArgumentNullException.ThrowIfNull(candidate.ModelConfiguration);
    }

    private static ConfigurationRecord Capture(ConfigurationCandidate candidate)
    {
        return ConfigurationRecord.Create(
            candidate.ModelConfiguration,
            candidate.WorkloadConfiguration,
            candidate.OptimizerConfiguration,
            candidate.ExecutionConfiguration
        );
    }

    private static void ValidateExecution(ExecutionConfiguration executionConfiguration)
    {
        ArgumentNullException.ThrowIfNull(executionConfiguration);
        if (!ExecutionConfigurations.Contains(executionConfiguration))
        {
            throw new ConfigurationValidationException(
                "execution_configuration is not a registered dotnet_optimized route."
            );
        }
    }
}

/// <summary>Raised when a syntactically complete configuration fails semantic validation.</summary>
internal sealed class ConfigurationValidationException : ArgumentException
{
    internal ConfigurationValidationException(string message)
        : base(message) { }
}
