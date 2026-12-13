using System;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace Kamerton.Contracts.V1;

/// <summary>Existing two-field route implementation row, also used by executed resident-forward support.</summary>
public sealed class TrainingStateResidencyRow
{
    /// <summary>Gets the existing affirmative protocol implementation state.</summary>
    public const string Implemented = "implemented";

    /// <summary>Gets the existing explicit nonimplementation state, never an internal failure.</summary>
    public const string NotStarted = "not_started";

    /// <summary>Captures a complete route and one of the two protocol-owned implementation states.</summary>
    public TrainingStateResidencyRow(ExecutionConfiguration resolvedExecution, string status)
    {
        ArgumentNullException.ThrowIfNull(resolvedExecution);
        if (status is not (Implemented or NotStarted))
        {
            throw new ArgumentException(
                "Route implementation status must be implemented or not_started.",
                nameof(status)
            );
        }
        ResolvedExecution = resolvedExecution;
        Status = status;
    }

    /// <summary>Gets the complete admitted execution identity, not a device-name inference.</summary>
    [JsonPropertyName("resolved_execution"), JsonPropertyOrder(0)]
    public ExecutionConfiguration ResolvedExecution { get; }

    /// <summary>Gets the implementation declaration, not a hardware predicate or timing verdict.</summary>
    [JsonPropertyName("status"), JsonPropertyOrder(1)]
    public string Status { get; }

    internal string RouteSha256 => ProtocolJson.CanonicalSha256(JsonSerializer.SerializeToUtf8Bytes(ResolvedExecution));
}
