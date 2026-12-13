using System;
using System.Collections.Generic;
using System.Collections.ObjectModel;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace Kamerton.Contracts.V1;

/// <summary>Closed, deeply immutable protocol request envelope.</summary>
public sealed class EngineRequest
{
    /// <summary>Creates one request while taking immutable snapshots of caller-owned values.</summary>
    [JsonConstructor]
    public EngineRequest(
        string contractId,
        string requestId,
        string verb,
        string outputDirectory,
        ExecutionConfiguration requestedExecution,
        bool allowSubstitution,
        JsonElement configuration,
        IReadOnlyList<ArtifactReference> inputs,
        IReadOnlyList<OutputDeclaration> expectedOutputs
    )
    {
        ArgumentNullException.ThrowIfNull(contractId);
        ArgumentNullException.ThrowIfNull(requestId);
        ArgumentNullException.ThrowIfNull(verb);
        ArgumentNullException.ThrowIfNull(outputDirectory);
        ArgumentNullException.ThrowIfNull(requestedExecution);
        ArgumentNullException.ThrowIfNull(inputs);
        ArgumentNullException.ThrowIfNull(expectedOutputs);

        ContractId = contractId;
        RequestId = requestId;
        Verb = verb;
        OutputDirectory = outputDirectory;
        RequestedExecution = requestedExecution;
        AllowSubstitution = allowSubstitution;
        Configuration = configuration.Clone();
        Inputs = Capture(inputs);
        ExpectedOutputs = Capture(expectedOutputs);
    }

    /// <summary>Versioned engine-protocol identity.</summary>
    [JsonPropertyName("contract_id"), JsonPropertyOrder(0)]
    public string ContractId { get; }

    /// <summary>Caller-provided request identity.</summary>
    [JsonPropertyName("request_id"), JsonPropertyOrder(1)]
    public string RequestId { get; }

    /// <summary>Requested ordinary protocol verb.</summary>
    [JsonPropertyName("verb"), JsonPropertyOrder(2)]
    public string Verb { get; }

    /// <summary>Authenticated root for every declared output.</summary>
    [JsonPropertyName("output_directory"), JsonPropertyOrder(3)]
    public string OutputDirectory { get; }

    /// <summary>Exact requested execution identity.</summary>
    [JsonPropertyName("requested_execution"), JsonPropertyOrder(4)]
    public ExecutionConfiguration RequestedExecution { get; }

    /// <summary>Whether execution-identity substitution is permitted.</summary>
    [JsonPropertyName("allow_substitution"), JsonPropertyOrder(5)]
    public bool AllowSubstitution { get; }

    /// <summary>Verb-specific closed configuration object.</summary>
    [JsonPropertyName("configuration"), JsonPropertyOrder(6)]
    public JsonElement Configuration { get; }

    /// <summary>Authenticated input artifact declarations.</summary>
    [JsonPropertyName("inputs"), JsonPropertyOrder(7)]
    public IReadOnlyList<ArtifactReference> Inputs { get; }

    /// <summary>Ordered outputs whose verified set precedes the report commit marker.</summary>
    [JsonPropertyName("expected_outputs"), JsonPropertyOrder(8)]
    public IReadOnlyList<OutputDeclaration> ExpectedOutputs { get; }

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
