using System.Collections.Generic;
using System.Linq;
using System.Text.Json.Serialization;
using Kamerton.Contracts.V1.Capability;

namespace Kamerton.Contracts.V1;

/// <summary>Complete protocol-1.0 capability result.</summary>
public sealed class CapabilitiesResult
{
    /// <summary>Creates and structurally validates one capability result.</summary>
    public CapabilitiesResult(
        string dtypeDenominatorId,
        IReadOnlyList<CapabilityDeviceRow> deviceRows,
        IReadOnlyList<CapabilityPredicateRow> predicateRows,
        string selftestFixtureRosterSha256,
        IReadOnlyList<TrainingStateResidencyRow> trainingStateResidency
    )
    {
        DtypeDenominatorId = CapabilityContractValidation.RequireIdentity(
            dtypeDenominatorId,
            nameof(dtypeDenominatorId)
        );
        DeviceRows = CapabilityContractValidation.Capture(deviceRows);
        PredicateRows = CapabilityContractValidation.Capture(predicateRows);
        SelftestFixtureRosterSha256 = CapabilityContractValidation.RequireSha256(
            selftestFixtureRosterSha256,
            nameof(selftestFixtureRosterSha256)
        );
        TrainingStateResidency = CapabilityContractValidation.Capture(trainingStateResidency);
        Repeatability = CapabilityContractValidation.Capture(
            TrainingStateResidency.Select(row => new RepeatabilityAssessmentRow(row.ResolvedExecution)).ToArray()
        );
        CapabilityResultValidator.Validate(this);
    }

    /// <summary>
    /// Copies this immutable envelope with the caller's independently observed resident-forward rows.
    /// </summary>
    /// <param name="rows">Actual engine-owned observations, defensively captured and structurally validated.</param>
    /// <returns>A new result preserving every other capability value; no capability decision is made here.</returns>
    public CapabilitiesResult WithResidentForwardSequence(IReadOnlyList<TrainingStateResidencyRow> rows)
    {
        System.ArgumentNullException.ThrowIfNull(rows);
        return new CapabilitiesResult(
            DtypeDenominatorId,
            DeviceRows,
            PredicateRows,
            SelftestFixtureRosterSha256,
            TrainingStateResidency,
            Repeatability,
            rows
        );
    }

    /// <summary>Reads required route assessment metadata without synthesizing a missing or mismatched array.</summary>
    [JsonConstructor]
    public CapabilitiesResult(
        string dtypeDenominatorId,
        IReadOnlyList<CapabilityDeviceRow> deviceRows,
        IReadOnlyList<CapabilityPredicateRow> predicateRows,
        string selftestFixtureRosterSha256,
        IReadOnlyList<TrainingStateResidencyRow> trainingStateResidency,
        IReadOnlyList<RepeatabilityAssessmentRow> repeatability,
        IReadOnlyList<TrainingStateResidencyRow>? residentForwardSequence = null
    )
        : this(dtypeDenominatorId, deviceRows, predicateRows, selftestFixtureRosterSha256, trainingStateResidency)
    {
        Repeatability = CapabilityContractValidation.Capture(repeatability);
        if (
            !Repeatability
                .Select(row => row.ResolvedExecution)
                .SequenceEqual(TrainingStateResidency.Select(row => row.ResolvedExecution))
        )
        {
            throw new System.ArgumentException(
                "Repeatability rows must equal the captured admitted-route denominator in order."
            );
        }
        ResidentForwardSequence = residentForwardSequence is null
            ? null
            : CapabilityContractValidation.Capture(residentForwardSequence);
        CapabilityResultValidator.Validate(this);
    }

    /// <summary>Gets the exact protocol-owned dtype denominator identity.</summary>
    [JsonPropertyName("dtype_denominator_id"), JsonPropertyOrder(0)]
    public string DtypeDenominatorId { get; }

    /// <summary>Gets complete device rows in canonical device-key order.</summary>
    [JsonPropertyName("device_rows"), JsonPropertyOrder(1)]
    public IReadOnlyList<CapabilityDeviceRow> DeviceRows { get; }

    /// <summary>Gets complete registered predicate rows in canonical key order.</summary>
    [JsonPropertyName("predicate_rows"), JsonPropertyOrder(2)]
    public IReadOnlyList<CapabilityPredicateRow> PredicateRows { get; }

    /// <summary>
    /// Gets the exact canonical full build-owned declared selftest roster digest, not an execution verdict.
    /// </summary>
    [JsonPropertyName("selftest_fixture_roster_sha256"), JsonPropertyOrder(3)]
    public string SelftestFixtureRosterSha256 { get; }

    /// <summary>Gets every admitted route's residency declaration in canonical route-digest order.</summary>
    [JsonPropertyName("training_state_residency"), JsonPropertyOrder(4)]
    public IReadOnlyList<TrainingStateResidencyRow> TrainingStateResidency { get; }

    /// <summary>Gets executed resident-forward support, or null when this producer does not report it.</summary>
    [JsonPropertyName("resident_forward_sequence"), JsonPropertyOrder(5)]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public IReadOnlyList<TrainingStateResidencyRow>? ResidentForwardSequence { get; }

    /// <summary>Gets route-local assessment status; discovery makes no repeatability or cost claim.</summary>
    [JsonPropertyName("repeatability"), JsonPropertyOrder(6)]
    public IReadOnlyList<RepeatabilityAssessmentRow> Repeatability { get; }
}
