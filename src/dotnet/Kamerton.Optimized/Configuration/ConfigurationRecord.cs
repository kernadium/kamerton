using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;

namespace Kamerton.Optimized.Configuration;

/// <summary>Typed parser output consumed by semantic configuration validation.</summary>
internal sealed record ConfigurationCandidate(
    string ContractId,
    ModelConfiguration ModelConfiguration,
    WorkloadConfiguration? WorkloadConfiguration,
    OptimizerConfiguration? OptimizerConfiguration,
    ExecutionConfiguration ExecutionConfiguration
);

/// <summary>Immutable validated graph-only or training configuration.</summary>
internal sealed record ConfigurationRecord
{
    private ConfigurationRecord(
        ModelConfiguration modelConfiguration,
        WorkloadConfiguration? workloadConfiguration,
        OptimizerConfiguration? optimizerConfiguration,
        ExecutionConfiguration executionConfiguration
    )
    {
        ModelConfiguration = modelConfiguration;
        WorkloadConfiguration = workloadConfiguration;
        OptimizerConfiguration = optimizerConfiguration;
        ExecutionConfiguration = executionConfiguration;
    }

    internal const string ContractId = "kamerton:configuration:1.0";

    internal ModelConfiguration ModelConfiguration { get; }

    internal WorkloadConfiguration? WorkloadConfiguration { get; }

    internal OptimizerConfiguration? OptimizerConfiguration { get; }

    internal ExecutionConfiguration ExecutionConfiguration { get; }

    internal static ConfigurationRecord Create(
        ModelConfiguration modelConfiguration,
        WorkloadConfiguration? workloadConfiguration,
        OptimizerConfiguration? optimizerConfiguration,
        ExecutionConfiguration executionConfiguration
    )
    {
        return new ConfigurationRecord(
            modelConfiguration,
            workloadConfiguration,
            optimizerConfiguration,
            executionConfiguration
        );
    }
}
