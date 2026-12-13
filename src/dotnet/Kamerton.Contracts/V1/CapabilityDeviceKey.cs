using System;
using System.Runtime.InteropServices;
using System.Text.Json.Serialization;
using Kamerton.Contracts.V1.Capability;

namespace Kamerton.Contracts.V1;

/// <summary>Closed projection-native target identity.</summary>
public sealed record TargetIdentity
{
    /// <summary>The only target-identity scheme admitted by protocol 1.0 C#.</summary>
    public const string DotNetRuntimeIdentifierScheme = "dotnet_rid";

    /// <summary>Creates one retained .NET runtime target identity.</summary>
    public TargetIdentity(string scheme, string value)
    {
        _ = CapabilityContractValidation.RequireIdentity(value, nameof(value));
        if (!string.Equals(scheme, DotNetRuntimeIdentifierScheme, StringComparison.Ordinal))
        {
            throw new ArgumentException("Protocol 1.0 C# target scheme must be dotnet_rid.", nameof(scheme));
        }

        Scheme = scheme;
        Value = value;
    }

    /// <summary>Gets the closed target-identity syntax scheme.</summary>
    [JsonPropertyName("scheme"), JsonPropertyOrder(0)]
    public string Scheme { get; }

    /// <summary>Gets the exact runtime-observed token for the selected scheme.</summary>
    [JsonPropertyName("value"), JsonPropertyOrder(1)]
    public string Value { get; }

    /// <summary>Observes the target identity of the executing .NET runtime.</summary>
    public static TargetIdentity ObserveCurrentRuntime()
    {
        return new TargetIdentity(DotNetRuntimeIdentifierScheme, RuntimeInformation.RuntimeIdentifier);
    }
}

/// <summary>Exact device route identity shared by capability rows and evidence.</summary>
public sealed record CapabilityDeviceKey
{
    /// <summary>Creates one complete registered device key.</summary>
    public CapabilityDeviceKey(
        string engineId,
        string backendId,
        string providerId,
        string deviceId,
        TargetIdentity targetIdentity
    )
    {
        EngineId = CapabilityContractValidation.RequireIdentity(engineId, nameof(engineId));
        BackendId = CapabilityContractValidation.RequireIdentity(backendId, nameof(backendId));
        ProviderId = CapabilityContractValidation.RequireIdentity(providerId, nameof(providerId));
        DeviceId = CapabilityContractValidation.RequireIdentity(deviceId, nameof(deviceId));
        TargetIdentity = targetIdentity ?? throw new ArgumentNullException(nameof(targetIdentity));
    }

    /// <summary>Gets the registered engine identity.</summary>
    [JsonPropertyName("engine_id"), JsonPropertyOrder(0)]
    public string EngineId { get; }

    /// <summary>Gets the registered backend identity.</summary>
    [JsonPropertyName("backend_id"), JsonPropertyOrder(1)]
    public string BackendId { get; }

    /// <summary>Gets the registered provider identity.</summary>
    [JsonPropertyName("provider_id"), JsonPropertyOrder(2)]
    public string ProviderId { get; }

    /// <summary>Gets the resolved device identity.</summary>
    [JsonPropertyName("device_id"), JsonPropertyOrder(3)]
    public string DeviceId { get; }

    /// <summary>Gets the closed projection-native target identity.</summary>
    [JsonPropertyName("target_identity"), JsonPropertyOrder(4)]
    public TargetIdentity TargetIdentity { get; }

    internal string ProviderRouteId => EngineId + "." + BackendId + "." + ProviderId;
}
