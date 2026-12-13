using System.Text.Json.Serialization;

namespace Kamerton.Contracts.V1;

/// <summary>Declares one output that must be published under the output directory.</summary>
/// <param name="Name">Canonical artifact role name.</param>
/// <param name="ContractId">Versioned artifact contract identity.</param>
/// <param name="MediaType">Declared artifact media type.</param>
/// <param name="Path">Request-relative output path.</param>
public sealed record OutputDeclaration(
    [property: JsonPropertyName("name"), JsonPropertyOrder(0)] string Name,
    [property: JsonPropertyName("contract_id"), JsonPropertyOrder(1)] string ContractId,
    [property: JsonPropertyName("media_type"), JsonPropertyOrder(2)] string MediaType,
    [property: JsonPropertyName("path"), JsonPropertyOrder(3)] string Path
);
