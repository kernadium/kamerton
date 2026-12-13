using System;
using System.Collections.Generic;
using System.Collections.ObjectModel;
using System.Linq;
using Kamerton.Contracts.V1.Configuration;

namespace Kamerton.Contracts.V1.Diagnostics;

/// <summary>Complete diagnostics-owned PRE or POST state schema.</summary>
internal sealed class CompletedResetStateSnapshot : IEquatable<CompletedResetStateSnapshot>
{
    internal const string SchemaId = "kamerton.educational-completed-reset-snapshot/v1";
    private readonly ReadOnlyCollection<CompletedResetParameterSnapshot> parameters;

    internal CompletedResetStateSnapshot(
        string schemaId,
        string configurationSha256,
        string parameterGenerationId,
        string optimizerVariantId,
        IReadOnlyList<CompletedResetParameterSnapshot> parameters,
        CompletedResetCohortSnapshot cohorts,
        CompletedResetLedgerSnapshot ledger,
        InitializationRecord initializationRecord,
        CompletedResetEventSnapshot? lastResetEvent
    )
    {
        Schema = schemaId;
        ConfigurationSha256 = configurationSha256;
        ParameterGenerationId = parameterGenerationId;
        OptimizerVariantId = optimizerVariantId;
        ArgumentNullException.ThrowIfNull(parameters);
        this.parameters = Array.AsReadOnly(
            CompletedResetSnapshotValidation.Capture(parameters, "Reset parameter snapshot is missing.")
        );
        Cohorts = cohorts ?? throw new ArgumentNullException(nameof(cohorts));
        Ledger = ledger ?? throw new ArgumentNullException(nameof(ledger));
        LastResetEvent = lastResetEvent;
        InitializationRecord = initializationRecord ?? throw new ArgumentNullException(nameof(initializationRecord));
    }

    internal CompletedResetCohortSnapshot Cohorts { get; }
    internal string ConfigurationSha256 { get; }
    internal CompletedResetLedgerSnapshot Ledger { get; }
    internal CompletedResetEventSnapshot? LastResetEvent { get; }
    internal string OptimizerVariantId { get; }
    internal string ParameterGenerationId { get; }
    internal IReadOnlyList<CompletedResetParameterSnapshot> Parameters => parameters;
    internal string Schema { get; }
    internal InitializationRecord InitializationRecord { get; }
    internal string ParameterSeed => InitializationRecord.ParameterSeed;

    public bool Equals(CompletedResetStateSnapshot? other)
    {
        return other is not null
            && string.Equals(Schema, other.Schema, StringComparison.Ordinal)
            && string.Equals(ConfigurationSha256, other.ConfigurationSha256, StringComparison.Ordinal)
            && string.Equals(ParameterGenerationId, other.ParameterGenerationId, StringComparison.Ordinal)
            && string.Equals(OptimizerVariantId, other.OptimizerVariantId, StringComparison.Ordinal)
            && parameters.SequenceEqual(other.parameters)
            && Cohorts == other.Cohorts
            && Ledger.Equals(other.Ledger)
            && InitializationRecord == other.InitializationRecord
            && Equals(LastResetEvent, other.LastResetEvent);
    }

    public override bool Equals(object? value)
    {
        return value is CompletedResetStateSnapshot other && Equals(other);
    }

    public override int GetHashCode()
    {
        HashCode hash = new();
        hash.Add(Schema, StringComparer.Ordinal);
        hash.Add(ConfigurationSha256, StringComparer.Ordinal);
        hash.Add(ParameterGenerationId, StringComparer.Ordinal);
        hash.Add(OptimizerVariantId, StringComparer.Ordinal);
        foreach (CompletedResetParameterSnapshot parameter in parameters)
        {
            hash.Add(parameter);
        }

        hash.Add(Cohorts);
        hash.Add(Ledger);
        hash.Add(InitializationRecord);
        hash.Add(LastResetEvent);
        return hash.ToHashCode();
    }

    public static bool operator ==(CompletedResetStateSnapshot? left, CompletedResetStateSnapshot? right)
    {
        return left is null ? right is null : left.Equals(right);
    }

    public static bool operator !=(CompletedResetStateSnapshot? left, CompletedResetStateSnapshot? right)
    {
        return !(left == right);
    }
}

/// <summary>Immutable input for independent reset-material replay.</summary>
internal sealed class CompletedResetMaterialReplayRequest : IEquatable<CompletedResetMaterialReplayRequest>
{
    private readonly ReadOnlyCollection<CompletedResetEventSliceSnapshot> selectedSlices;

    internal CompletedResetMaterialReplayRequest(
        string configurationSha256,
        string currentParameterGenerationId,
        string parameterSeed,
        string initializationIdentitySha256,
        IReadOnlyList<CompletedResetEventSliceSnapshot> selectedSlices
    )
    {
        ConfigurationSha256 = configurationSha256;
        CurrentParameterGenerationId = currentParameterGenerationId;
        ParameterSeed = parameterSeed;
        InitializationIdentitySha256 = initializationIdentitySha256;
        ArgumentNullException.ThrowIfNull(selectedSlices);
        this.selectedSlices = Array.AsReadOnly(
            CompletedResetSnapshotValidation.Capture(selectedSlices, "Reset event slice is missing.")
        );
    }

    internal string ConfigurationSha256 { get; }

    internal string CurrentParameterGenerationId { get; }

    internal string InitializationIdentitySha256 { get; }

    internal string ParameterSeed { get; }

    internal IReadOnlyList<CompletedResetEventSliceSnapshot> SelectedSlices => selectedSlices;

    public bool Equals(CompletedResetMaterialReplayRequest? other)
    {
        return other is not null
            && string.Equals(ConfigurationSha256, other.ConfigurationSha256, StringComparison.Ordinal)
            && string.Equals(CurrentParameterGenerationId, other.CurrentParameterGenerationId, StringComparison.Ordinal)
            && string.Equals(ParameterSeed, other.ParameterSeed, StringComparison.Ordinal)
            && string.Equals(InitializationIdentitySha256, other.InitializationIdentitySha256, StringComparison.Ordinal)
            && selectedSlices.SequenceEqual(other.selectedSlices);
    }

    public override bool Equals(object? value)
    {
        return value is CompletedResetMaterialReplayRequest other && Equals(other);
    }

    public override int GetHashCode()
    {
        HashCode hash = new();
        hash.Add(ConfigurationSha256, StringComparer.Ordinal);
        hash.Add(CurrentParameterGenerationId, StringComparer.Ordinal);
        hash.Add(ParameterSeed, StringComparer.Ordinal);
        hash.Add(InitializationIdentitySha256, StringComparer.Ordinal);
        foreach (CompletedResetEventSliceSnapshot selectedSlice in selectedSlices)
        {
            hash.Add(selectedSlice);
        }

        return hash.ToHashCode();
    }

    public static bool operator ==(
        CompletedResetMaterialReplayRequest? left,
        CompletedResetMaterialReplayRequest? right
    )
    {
        return left is null ? right is null : left.Equals(right);
    }

    public static bool operator !=(
        CompletedResetMaterialReplayRequest? left,
        CompletedResetMaterialReplayRequest? right
    )
    {
        return !(left == right);
    }
}

/// <summary>One independently replayed reset-material slice with its event bindings.</summary>
internal sealed record CompletedResetMaterialSlice(
    CompletedResetEventSliceSnapshot Selection,
    CompletedResetBinary32Payload UpProjectionRow,
    CompletedResetBinary32Payload GateProjectionRow,
    CompletedResetBinary32Payload DownProjectionColumn,
    string UpProjectionEventSha256,
    string GateProjectionEventSha256,
    string DownProjectionEventSha256
);
