using System;
using Kamerton.Contracts.V1;
using Kamerton.Educational.Configuration;

namespace Kamerton.Educational.Runner.Executions;

/// <summary>
/// Maps the protocol execution DTO at the runner boundary to an engine-internal validated value.
/// </summary>
internal static class ExecutionConfigurationMapper
{
    internal static ValidatedExecutionConfiguration FromProtocol(ExecutionConfiguration execution)
    {
        ExecutionConfigurationResolution resolution = Resolve(execution);
        return resolution.Error is not null
            ? throw resolution.Error
            : resolution.EvaluatedExecution
                ?? throw new InvalidOperationException("A valid resolution must carry an identity.");
    }

    internal static ExecutionConfigurationResolution Resolve(ExecutionConfiguration execution)
    {
        ArgumentNullException.ThrowIfNull(execution);
        EducationalExecutionProfile? profile = ResolveProfile(execution.ConfigurationId);
        if (profile is null)
        {
            return new ExecutionConfigurationResolution(
                null,
                new ArgumentException("configuration_id is unsupported.")
            );
        }

        ValidatedExecutionConfiguration evaluated = new(profile.Value);
        try
        {
            TrainingRecipeDtype.RequireAllowed(execution);
            ValidateRequestedIdentity(execution, ToProtocol(evaluated));
            return new ExecutionConfigurationResolution(evaluated, null);
        }
        catch (ArgumentException error)
        {
            return new ExecutionConfigurationResolution(evaluated, error);
        }
    }

    internal static ExecutionConfiguration ToProtocol(ValidatedExecutionConfiguration execution)
    {
        ArgumentNullException.ThrowIfNull(execution);
        return execution.Profile switch
        {
            EducationalExecutionProfile.Fp32Diagnostic => CreateProtocol(
                EducationalExecutionCatalog.Fp32DiagnosticConfigurationId,
                "fp32",
                "fp32"
            ),
            EducationalExecutionProfile.Bfloat16Conformance => CreateProtocol(
                EducationalExecutionCatalog.Bfloat16ConformanceConfigurationId,
                "bf16",
                "bf16"
            ),
            _ => throw new ArgumentOutOfRangeException(
                nameof(execution),
                "Execution profile is outside the closed educational-engine set."
            ),
        };
    }

    private static EducationalExecutionProfile? ResolveProfile(string configurationId)
    {
        return configurationId switch
        {
            EducationalExecutionCatalog.Fp32DiagnosticConfigurationId => EducationalExecutionProfile.Fp32Diagnostic,
            EducationalExecutionCatalog.Bfloat16ConformanceConfigurationId =>
                EducationalExecutionProfile.Bfloat16Conformance,
            _ => null,
        };
    }

    private static void ValidateRequestedIdentity(ExecutionConfiguration requested, ExecutionConfiguration canonical)
    {
        RequireEqual(requested.EngineId, canonical.EngineId, "engine_id");
        RequireEqual(requested.BackendId, canonical.BackendId, "backend_id");
        RequireEqual(requested.ProviderId, canonical.ProviderId, "provider_id");
        RequireEqual(requested.ConfigurationId, canonical.ConfigurationId, "configuration_id");
        RequireEqual(requested.TargetId, canonical.TargetId, "target_id");
        RequireEqual(requested.DeviceId, canonical.DeviceId, "device_id");
        RequireEqual(requested.MasterDtype, canonical.MasterDtype, "master_dtype");
        RequireEqual(requested.ComputeDtype, canonical.ComputeDtype, "compute_dtype");
        RequireEqual(requested.AccumulationDtype, canonical.AccumulationDtype, "accumulation_dtype");
        RequireEqual(requested.StorageDtype, canonical.StorageDtype, "storage_dtype");
        RequireEqual(
            requested.MaterializationPermission,
            canonical.MaterializationPermission,
            "materialization_permission"
        );
    }

    private static ExecutionConfiguration CreateProtocol(
        string configurationId,
        string computeDtype,
        string storageDtype
    )
    {
        return new ExecutionConfiguration(
            "dotnet_educational",
            "cpu_scalar",
            EducationalExecutionCatalog.ProviderId,
            configurationId,
            "cpu",
            "host_cpu",
            "fp32",
            computeDtype,
            "fp32",
            storageDtype,
            "forbid"
        );
    }

    private static void RequireEqual(string actual, string expected, string label)
    {
        if (!string.Equals(actual, expected, StringComparison.Ordinal))
        {
            throw new ArgumentException($"{label} is unsupported.");
        }
    }
}

/// <summary>
/// Carries the canonical identity established by configuration-row evaluation even when the
/// caller's requested fields contradict that identity.
/// </summary>
internal sealed record ExecutionConfigurationResolution(
    ValidatedExecutionConfiguration? EvaluatedExecution,
    ArgumentException? Error
);
