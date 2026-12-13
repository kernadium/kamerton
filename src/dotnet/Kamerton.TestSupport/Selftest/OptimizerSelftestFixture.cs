using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.Json;
using Kamerton.Diagnostics;
using Kamerton.SnapshotArtifacts.Selftest;

namespace Kamerton.TestSupport.Selftest;

/// <summary>Reads the retained optimizer test inputs and catalog without invoking either engine.</summary>
internal static class OptimizerSelftestFixture
{
    /// <summary>Authenticates a full case, or exposes only the inputs allowed for a live trajectory.</summary>
    internal static RetainedSelftestCase ReadCase(bool bfloat16, bool hybrid, bool inputsOnly = false)
    {
        RetainedSelftestArtifact source = SelftestFixtureInventory.Current.ReadCaseManifest(
            hybrid ? "3" : "2a",
            bfloat16 ? "bf16" : "fp32"
        );
        string digest = source.Identity.Sha256;
        byte[] bytes = source.CopyBytes();
        if (!inputsOnly)
        {
            return RetainedSelftestCase.Authenticate(bytes, (ulong)bytes.LongLength, digest, Read);
        }
        using JsonDocument manifest = JsonDocument.Parse(bytes);
        string[] roles =
        [
            "configuration",
            "logical_input",
            "logical_target",
            "initial_parameters",
            "initial_optimizer_state",
            "initial_optimizer_state_tensorpack",
            "initial_neuron_reset_ledger",
            "initialization_record",
            "neuron_reset_event",
            "apply01_freeze_selection",
            "apply02_freeze_selection",
            "apply03_freeze_selection",
            "apply04_freeze_selection",
        ];
        HashSet<string> allowed =
        [
            .. manifest
                .RootElement.GetProperty("artifacts")
                .EnumerateArray()
                .Where(artifact => roles.Contains(artifact.GetProperty("role").GetString(), StringComparer.Ordinal))
                .Select(artifact => artifact.GetProperty("sha256").GetString()!),
        ];
        byte[] ReadInput(string identity)
        {
            return allowed.Contains(identity)
                ? Read(identity)
                : throw new InvalidOperationException(
                    "Sequence must not read a later starting state or expected evidence."
                );
        }
        return RetainedSelftestCase.Authenticate(bytes, (ulong)bytes.LongLength, digest, ReadInput);
    }

    /// <summary>Decodes the exact retained elementary-envelope catalog for the test comparator.</summary>
    internal static ElementaryEnvelopeCatalog ReadEnvelopeCatalog()
    {
        return RetainedEnvelopeCatalog.Read(SelftestFixtureInventory.Current.ReadEnvelopeCatalog());
    }

    private static byte[] Read(string digest)
    {
        return DeclaredSelftestRoster.ReadResource(
            typeof(DeclaredSelftestRoster).Assembly,
            "Kamerton.SnapshotArtifacts.Selftest." + digest
        );
    }
}
