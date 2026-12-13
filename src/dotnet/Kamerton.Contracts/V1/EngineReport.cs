using System;
using System.Collections.Generic;
using System.Collections.ObjectModel;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace Kamerton.Contracts.V1;

/// <summary>Closed, deeply immutable protocol result envelope.</summary>
public sealed class EngineReport
{
    /// <summary>Creates one report while taking immutable snapshots of caller-owned values.</summary>
    [JsonConstructor]
    public EngineReport(
        string contractId,
        string requestId,
        string requestSha256,
        string verb,
        string status,
        int exitCode,
        ExecutionConfiguration requestedExecution,
        ExecutionConfiguration resolvedExecution,
        IReadOnlyList<ArtifactReference> inputs,
        IReadOnlyList<ArtifactReference> outputs,
        CapabilityRefusal? refusal,
        ProtocolError? error,
        CapabilitiesResult? capabilities,
        JsonElement provenance
    )
    {
        ArgumentNullException.ThrowIfNull(contractId);
        ArgumentNullException.ThrowIfNull(requestId);
        ArgumentNullException.ThrowIfNull(requestSha256);
        ArgumentNullException.ThrowIfNull(verb);
        ArgumentNullException.ThrowIfNull(status);
        ArgumentNullException.ThrowIfNull(requestedExecution);
        ArgumentNullException.ThrowIfNull(resolvedExecution);
        ArgumentNullException.ThrowIfNull(inputs);
        ArgumentNullException.ThrowIfNull(outputs);

        ContractId = contractId;
        RequestId = requestId;
        RequestSha256 = requestSha256;
        Verb = verb;
        Status = status;
        ExitCode = exitCode;
        RequestedExecution = requestedExecution;
        ResolvedExecution = resolvedExecution;
        Inputs = Capture(inputs);
        Outputs = Capture(outputs);
        Refusal = refusal;
        Error = error;
        Capabilities = capabilities;
        Provenance = provenance.Clone();
    }

    /// <summary>Versioned engine-protocol identity.</summary>
    [JsonPropertyName("contract_id"), JsonPropertyOrder(0)]
    public string ContractId { get; }

    /// <summary>Caller-provided request identity.</summary>
    [JsonPropertyName("request_id"), JsonPropertyOrder(1)]
    public string RequestId { get; }

    /// <summary>RFC 8785 SHA-256 identity of the request.</summary>
    [JsonPropertyName("request_sha256"), JsonPropertyOrder(2)]
    public string RequestSha256 { get; }

    /// <summary>Executed ordinary protocol verb.</summary>
    [JsonPropertyName("verb"), JsonPropertyOrder(3)]
    public string Verb { get; }

    /// <summary>Shared status class matching the process exit code.</summary>
    [JsonPropertyName("status"), JsonPropertyOrder(4)]
    public string Status { get; }

    /// <summary>Shared process exit classification.</summary>
    [JsonPropertyName("exit_code"), JsonPropertyOrder(5)]
    public int ExitCode { get; }

    /// <summary>Execution identity requested by the caller.</summary>
    [JsonPropertyName("requested_execution"), JsonPropertyOrder(6)]
    public ExecutionConfiguration RequestedExecution { get; }

    /// <summary>Execution identity selected by the engine.</summary>
    [JsonPropertyName("resolved_execution"), JsonPropertyOrder(7)]
    public ExecutionConfiguration ResolvedExecution { get; }

    /// <summary>Authenticated input artifact evidence.</summary>
    [JsonPropertyName("inputs"), JsonPropertyOrder(8)]
    public IReadOnlyList<ArtifactReference> Inputs { get; }

    /// <summary>Committed output artifact evidence.</summary>
    [JsonPropertyName("outputs"), JsonPropertyOrder(9)]
    public IReadOnlyList<ArtifactReference> Outputs { get; }

    /// <summary>Predicate-linked capability refusal, when applicable.</summary>
    [JsonPropertyName("refusal"), JsonPropertyOrder(10)]
    public CapabilityRefusal? Refusal { get; }

    /// <summary>Typed operation error, when applicable.</summary>
    [JsonPropertyName("error"), JsonPropertyOrder(11)]
    public ProtocolError? Error { get; }

    /// <summary>Complete capability result for a successful capabilities report.</summary>
    [JsonPropertyName("capabilities"), JsonPropertyOrder(12)]
    public CapabilitiesResult? Capabilities { get; }

    /// <summary>Implementation and build evidence.</summary>
    [JsonPropertyName("provenance"), JsonPropertyOrder(13)]
    public JsonElement Provenance { get; }

    private static ReadOnlyCollection<TValue> Capture<TValue>(IReadOnlyList<TValue> values)
    {
        TValue[] captured = new TValue[values.Count];
        for (int index = 0; index < values.Count; index++)
        {
            captured[index] = values[index];
        }

        return Array.AsReadOnly(captured);
    }
}
