using System;
using System.Collections.Frozen;
using System.Collections.Generic;
using Kamerton.Contracts.Configuration;
using Kamerton.Contracts.V1;

namespace Kamerton.RunnerSupport.RequestContracts;

/// <summary>The current state-lineage contract's closed single-update roles; no implicit state discovery.</summary>
internal static class ApplyOptimizerRequestContract
{
    private const string Verb = "apply-optimizer";

    private static readonly FrozenSet<string> AdmittedRoles = FrozenSet.Create(
        StringComparer.Ordinal,
        "parameters",
        "optimizer_state",
        "optimizer_state_tensorpack",
        "neuron_reset_ledger",
        "initialization_record",
        "last_reset_event",
        "gradient_snapshot",
        "gradient_snapshot_report",
        "freeze_selection"
    );

    internal static AdmittedConfiguration Admit(EngineRequest request)
    {
        AdmittedConfiguration configuration = ForwardRequestContract.AdmitConfiguration(request);
        if (
            request.Verb != Verb
            || configuration.OptimizerConfiguration is null
            || configuration.WorkloadConfiguration?.LossIdentity is null
        )
        {
            throw new ArgumentException(
                "apply-optimizer requires an optimizer and the gradient producer's complete loss configuration."
            );
        }

        HashSet<string> names = StateVerbRequestContract.CollectInputRoles(request, Verb, AdmittedRoles);
        names.Remove("last_reset_event");
        if (
            !names.SetEquals([
                "parameters",
                "optimizer_state",
                "optimizer_state_tensorpack",
                "neuron_reset_ledger",
                "initialization_record",
                "gradient_snapshot",
                "gradient_snapshot_report",
                "freeze_selection",
            ])
        )
        {
            throw new ArgumentException(
                "apply-optimizer requires exactly its complete persisted state, lineage, gradients and freeze selection."
            );
        }

        StateVerbRequestContract.RequireNextStateOutputs(
            request,
            Verb,
            Verb,
            AdmittedRoles,
            "apply-optimizer requires all four next-state artifacts."
        );
        return configuration;
    }
}
