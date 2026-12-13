using System.Text.Json.Serialization;

namespace Kamerton.Contracts.V1;

/// <summary>Explicit engine, backend, device, provider, and dtype execution identity.</summary>
/// <param name="EngineId">Registered engine identity.</param>
/// <param name="BackendId">Registered backend identity.</param>
/// <param name="ProviderId">Concrete numerical provider identity.</param>
/// <param name="ConfigurationId">Registered immutable configuration identity.</param>
/// <param name="TargetId">Execution-target identity.</param>
/// <param name="DeviceId">Resolved device identity.</param>
/// <param name="MasterDtype">Optimizer-owned parameter dtype.</param>
/// <param name="ComputeDtype">Graph-operation boundary dtype.</param>
/// <param name="AccumulationDtype">Reduction accumulator dtype.</param>
/// <param name="StorageDtype">Physical tensor storage dtype.</param>
/// <param name="MaterializationPermission">Declared materialization policy.</param>
public sealed record ExecutionConfiguration(
    [property: JsonPropertyName("engine_id"), JsonPropertyOrder(0)] string EngineId,
    [property: JsonPropertyName("backend_id"), JsonPropertyOrder(1)] string BackendId,
    [property: JsonPropertyName("provider_id"), JsonPropertyOrder(2)] string ProviderId,
    [property: JsonPropertyName("configuration_id"), JsonPropertyOrder(3)] string ConfigurationId,
    [property: JsonPropertyName("target_id"), JsonPropertyOrder(4)] string TargetId,
    [property: JsonPropertyName("device_id"), JsonPropertyOrder(5)] string DeviceId,
    [property: JsonPropertyName("master_dtype"), JsonPropertyOrder(6)] string MasterDtype,
    [property: JsonPropertyName("compute_dtype"), JsonPropertyOrder(7)] string ComputeDtype,
    [property: JsonPropertyName("accumulation_dtype"), JsonPropertyOrder(8)] string AccumulationDtype,
    [property: JsonPropertyName("storage_dtype"), JsonPropertyOrder(9)] string StorageDtype,
    [property: JsonPropertyName("materialization_permission"), JsonPropertyOrder(10)] string MaterializationPermission
);
