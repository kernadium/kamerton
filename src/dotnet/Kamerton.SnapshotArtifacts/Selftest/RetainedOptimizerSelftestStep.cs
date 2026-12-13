using System;
using System.Globalization;

namespace Kamerton.SnapshotArtifacts.Selftest;

/// <summary>Authenticates the retained optimizer input members, not the expected output or a verdict.</summary>
internal sealed record RetainedOptimizerSelftestStep(
    uint ApplyIndex,
    RetainedSelftestArtifact Parameters,
    RetainedSelftestArtifact Descriptor,
    RetainedSelftestArtifact State,
    RetainedSelftestArtifact Ledger,
    RetainedSelftestArtifact Gradients,
    RetainedSelftestArtifact Freeze,
    RetainedSelftestArtifact Initialization,
    RetainedSelftestArtifact? Reset
)
{
    internal RetainedOptimizerSelftestState StartingState =>
        new(Parameters, Descriptor, State, Ledger, Initialization, Reset);

    internal static RetainedOptimizerSelftestStep Read(RetainedSelftestCase fixture, uint applyIndex)
    {
        if (applyIndex is < 1 or > 4)
        {
            throw new ArgumentOutOfRangeException(
                nameof(applyIndex),
                "The retained optimizer cases contain exactly four applies."
            );
        }
        string prefix = "apply" + applyIndex.ToString("D2", CultureInfo.InvariantCulture) + "_";
        return new RetainedOptimizerSelftestStep(
            applyIndex,
            fixture.ReadTensorPack(prefix + "starting_parameters"),
            fixture.ReadArtifact(
                prefix + "starting_optimizer_state",
                "kamerton:optimizer_state:1.0",
                "application/json"
            ),
            fixture.ReadTensorPack(prefix + "starting_optimizer_state_tensorpack"),
            fixture.ReadArtifact(
                prefix + "starting_neuron_reset_ledger",
                "kamerton:optimizer_state:1.0",
                "application/json"
            ),
            fixture.ReadTensorPack(prefix + "expected_gradient_snapshot"),
            fixture.ReadArtifact(prefix + "freeze_selection", "kamerton:engine_protocol:1.0", "application/json"),
            fixture.ReadArtifact("initialization_record", "kamerton:initialization:1.0", "application/json"),
            applyIndex >= 3
                ? fixture.ReadArtifact("neuron_reset_event", "kamerton:engine_protocol:1.0", "application/json")
                : null
        );
    }
}
