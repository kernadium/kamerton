using System;
using System.Collections.Generic;
using System.Text.Json.Serialization;
using Kamerton.Contracts.V1.Capability;

namespace Kamerton.Contracts.V1;

/// <summary>Complete capability facts for one exact executable device route.</summary>
/// <param name="deviceKey">Complete device-route identity.</param>
/// <param name="topology">Exact nine-slot topology denominator.</param>
/// <param name="dtypeCapabilities">Complete canonical dtype rows.</param>
/// <param name="instructionRoutes">Declared instruction routes in canonical order.</param>
public sealed class CapabilityDeviceRow(
    CapabilityDeviceKey deviceKey,
    CapabilityTopology topology,
    IReadOnlyList<DtypeCapabilityRow> dtypeCapabilities,
    IReadOnlyList<InstructionRoute> instructionRoutes
) : CapabilityDeviceKeyRow(deviceKey)
{
    /// <summary>Gets the exact nine-slot topology denominator.</summary>
    [JsonPropertyName("topology"), JsonPropertyOrder(5)]
    public CapabilityTopology Topology { get; } = topology ?? throw new ArgumentNullException(nameof(topology));

    /// <summary>Gets the complete canonical dtype denominator rows.</summary>
    [JsonPropertyName("dtype_capabilities"), JsonPropertyOrder(6)]
    public IReadOnlyList<DtypeCapabilityRow> DtypeCapabilities { get; } =
        CapabilityContractValidation.Capture(dtypeCapabilities);

    /// <summary>Gets declared instruction routes in canonical order.</summary>
    [JsonPropertyName("instruction_routes"), JsonPropertyOrder(7)]
    public IReadOnlyList<InstructionRoute> InstructionRoutes { get; } =
        CapabilityContractValidation.Capture(instructionRoutes);
}
