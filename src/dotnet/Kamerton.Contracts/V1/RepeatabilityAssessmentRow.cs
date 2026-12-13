using System;
using System.Text.Json.Serialization;

namespace Kamerton.Contracts.V1;

/// <summary>Reports the absence of an executed repeatability assessment for one admitted route.</summary>
/// <remarks>Discovery does not execute the independent conformance runs or a paired cost measurement.</remarks>
public sealed class RepeatabilityAssessmentRow
{
    /// <summary>Captures a route without claiming a comparison, exception or capability failure.</summary>
    public RepeatabilityAssessmentRow(ExecutionConfiguration resolvedExecution)
        : this(resolvedExecution, "repeatable", "not_assessed") { }

    /// <summary>Reads this producer's unassessed row without normalizing an unsupported assessment claim.</summary>
    [JsonConstructor]
    public RepeatabilityAssessmentRow(ExecutionConfiguration resolvedExecution, string declaration, string status)
    {
        ArgumentNullException.ThrowIfNull(resolvedExecution);
        if (declaration != "repeatable" || status != "not_assessed")
        {
            throw new ArgumentException(
                "An executed assessment requires retained evidence; this producer reports only unassessed routes."
            );
        }
        ResolvedExecution = resolvedExecution;
        Declaration = declaration;
        Status = status;
    }

    /// <summary>Gets the complete route, including its actual dtype and provider controls.</summary>
    [JsonPropertyName("resolved_execution"), JsonPropertyOrder(0)]
    public ExecutionConfiguration ResolvedExecution { get; }

    /// <summary>Gets the default route property, not a claim that independent runs have matched.</summary>
    [JsonPropertyName("declaration"), JsonPropertyOrder(1)]
    public string Declaration { get; }

    /// <summary>Gets an unassessed observation, not an affirmative or negative hardware predicate.</summary>
    [JsonPropertyName("status"), JsonPropertyOrder(2)]
    public string Status { get; }
}
