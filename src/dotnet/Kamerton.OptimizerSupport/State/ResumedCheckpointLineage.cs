using System;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;

namespace Kamerton.OptimizerSupport.State;

/// <summary>Authenticated persisted initialization record and optional last neuron-reset event.</summary>
internal sealed record ResumedCheckpointLineage(
    InitializationRecord InitializationRecord,
    NeuronResetEvent? LastResetEvent
)
{
    internal static ResumedCheckpointLineage Decode(
        ModelConfiguration modelConfiguration,
        string initializationEventIdentitySha256,
        ReadOnlySpan<byte> initializationRecordPayload,
        ReadOnlySpan<byte> lastResetEventPayload,
        string? lastResetEventSha256
    )
    {
        ArgumentNullException.ThrowIfNull(modelConfiguration);
        try
        {
            InitializationRecord record = InitializationRecordCodec.Parse(
                initializationRecordPayload,
                initializationRecordPayload.Length,
                initializationEventIdentitySha256
            );
            record.RequireLineage(modelConfiguration, initializationEventIdentitySha256);
            NeuronResetEvent? reset =
                lastResetEventPayload.IsEmpty && lastResetEventSha256 is null
                    ? null
                    : NeuronResetEventCodec.Decode(
                        lastResetEventPayload,
                        lastResetEventSha256
                            ?? throw new OptimizerException("Checkpoint reset bytes require their retained SHA-256.")
                    );
            return new ResumedCheckpointLineage(record, reset);
        }
        catch (InitializationRecordException error)
        {
            throw new OptimizerException("Persisted initialization record or lineage is invalid.", error);
        }
    }
}
