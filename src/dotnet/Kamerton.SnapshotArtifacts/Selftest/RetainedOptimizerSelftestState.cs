using System;
using System.Globalization;
using System.Text.Json;
using Kamerton.Contracts.V1.Configuration;

namespace Kamerton.SnapshotArtifacts.Selftest;

/// <summary>Exact authenticated state members for native resume; expected state is read only for comparison.</summary>
internal sealed record RetainedOptimizerSelftestState(
    RetainedSelftestArtifact Parameters,
    RetainedSelftestArtifact Descriptor,
    RetainedSelftestArtifact State,
    RetainedSelftestArtifact Ledger,
    RetainedSelftestArtifact Initialization,
    RetainedSelftestArtifact? Reset
)
{
    internal static OptimizerConfiguration RequireOptimizer(OptimizerConfiguration? optimizerConfiguration)
    {
        return optimizerConfiguration
            ?? throw new JsonException("Optimizer selftest requires its retained optimizer configuration.");
    }

    internal static RetainedOptimizerSelftestState ReadInitial(RetainedSelftestCase fixture)
    {
        return new(
            fixture.ReadTensorPack("initial_parameters"),
            fixture.ReadArtifact("initial_optimizer_state", "kamerton:optimizer_state:1.0", "application/json"),
            fixture.ReadTensorPack("initial_optimizer_state_tensorpack"),
            fixture.ReadArtifact("initial_neuron_reset_ledger", "kamerton:optimizer_state:1.0", "application/json"),
            fixture.ReadArtifact("initialization_record", "kamerton:initialization:1.0", "application/json"),
            null
        );
    }

    internal static RetainedOptimizerSelftestState ReadGolden(RetainedSelftestCase fixture, uint applyIndex)
    {
        if (applyIndex is < 1 or > 4)
        {
            throw new ArgumentOutOfRangeException(nameof(applyIndex));
        }
        string prefix = "apply" + applyIndex.ToString("D2", CultureInfo.InvariantCulture) + "_next_";
        return new(
            fixture.ReadTensorPack(prefix + "parameters"),
            fixture.ReadArtifact(prefix + "optimizer_state", "kamerton:optimizer_state:1.0", "application/json"),
            fixture.ReadTensorPack(prefix + "optimizer_state_tensorpack"),
            fixture.ReadArtifact(prefix + "neuron_reset_ledger", "kamerton:optimizer_state:1.0", "application/json"),
            fixture.ReadArtifact("initialization_record", "kamerton:initialization:1.0", "application/json"),
            applyIndex >= 3
                ? fixture.ReadArtifact("neuron_reset_event", "kamerton:engine_protocol:1.0", "application/json")
                : null
        );
    }
}
