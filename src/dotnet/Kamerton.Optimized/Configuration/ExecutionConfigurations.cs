using System;
using Kamerton.Contracts.V1;

namespace Kamerton.Optimized.Configuration;

/// <summary>Owns the exact CPU SIMD identities used by configuration and runner admission.</summary>
public static class ExecutionConfigurations
{
    /// <summary>Gets the exact fp32 CPU SIMD configuration, without asserting host support.</summary>
    public static ExecutionConfiguration Float32Route { get; } =
        new(
            EngineId: "dotnet_optimized",
            BackendId: "cpu_simd",
            ProviderId: "project_owned_simd",
            ConfigurationId: "dotnet_optimized_cpu_simd_fp32",
            TargetId: "cpu",
            DeviceId: "host_cpu",
            MasterDtype: "fp32",
            ComputeDtype: "fp32",
            AccumulationDtype: "fp32",
            StorageDtype: "fp32",
            MaterializationPermission: "forbid"
        );

    /// <summary>Gets the exact bf16-storage CPU SIMD configuration, without asserting native BF16 ISA.</summary>
    public static ExecutionConfiguration BFloat16Route { get; } =
        Float32Route with
        {
            ConfigurationId = "dotnet_optimized_cpu_simd_bf16",
            ComputeDtype = "bf16",
            StorageDtype = "bf16",
        };

    internal static bool Contains(ExecutionConfiguration execution)
    {
        ArgumentNullException.ThrowIfNull(execution);
        return execution == Find(execution.ConfigurationId);
    }

    internal static ExecutionConfiguration? Find(string configurationId)
    {
        return configurationId switch
        {
            "dotnet_optimized_cpu_simd_fp32" => Float32Route,
            "dotnet_optimized_cpu_simd_bf16" => BFloat16Route,
            _ => null,
        };
    }
}
