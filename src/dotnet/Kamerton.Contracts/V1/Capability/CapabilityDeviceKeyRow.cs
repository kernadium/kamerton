using System;
using System.Text.Json.Serialization;

namespace Kamerton.Contracts.V1.Capability;

/// <summary>Shared device-route identity fields for capability rows.</summary>
public abstract class CapabilityDeviceKeyRow
{
    private protected CapabilityDeviceKeyRow(CapabilityDeviceKey deviceKey)
    {
        DeviceKey = deviceKey ?? throw new ArgumentNullException(nameof(deviceKey));
    }

    /// <summary>Gets the registered engine identity.</summary>
    [JsonPropertyName("engine_id"), JsonPropertyOrder(0)]
    public string EngineId => DeviceKey.EngineId;

    /// <summary>Gets the registered backend identity.</summary>
    [JsonPropertyName("backend_id"), JsonPropertyOrder(1)]
    public string BackendId => DeviceKey.BackendId;

    /// <summary>Gets the registered provider identity.</summary>
    [JsonPropertyName("provider_id"), JsonPropertyOrder(2)]
    public string ProviderId => DeviceKey.ProviderId;

    /// <summary>Gets the resolved device identity.</summary>
    [JsonPropertyName("device_id"), JsonPropertyOrder(3)]
    public string DeviceId => DeviceKey.DeviceId;

    /// <summary>Gets the closed projection-native target identity.</summary>
    [JsonPropertyName("target_identity"), JsonPropertyOrder(4)]
    public TargetIdentity TargetIdentity => DeviceKey.TargetIdentity;

    internal CapabilityDeviceKey DeviceKey { get; }
}
