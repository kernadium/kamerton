using System;
using System.Collections.Frozen;
using System.Collections.Generic;
using Kamerton.Contracts.Configuration;
using Kamerton.Contracts.V1;

namespace Kamerton.RunnerSupport.RequestContracts;

/// <summary>
/// Closed batchless reset roles, including explicit incoming lineage and optional state-producer authority.
/// </summary>
internal static class ResetRequestContract
{
    private const string Verb = "reset-neurons";

    private static readonly FrozenSet<string> AdmittedRoles = FrozenSet.Create(
        StringComparer.Ordinal,
        "parameters",
        "optimizer_state",
        "optimizer_state_tensorpack",
        "neuron_reset_ledger",
        "initialization_record",
        "last_reset_event",
        "parameter_state_report",
        "reset_selection",
        "neuron_reset_event"
    );

    internal static AdmittedConfiguration Admit(EngineRequest request)
    {
        AdmittedConfiguration configuration = ForwardRequestContract.AdmitConfiguration(request);
        if (
            request.Verb != Verb
            || configuration.OptimizerConfiguration is null
            || configuration.WorkloadConfiguration is not null
        )
        {
            throw new ArgumentException("reset-neurons requires an optimizer and no batch workload.");
        }

        HashSet<string> inputs = StateVerbRequestContract.CollectInputRoles(request, Verb, AdmittedRoles);
        inputs.Remove("last_reset_event");
        inputs.Remove("parameter_state_report");
        if (
            !inputs.SetEquals([
                "parameters",
                "optimizer_state",
                "optimizer_state_tensorpack",
                "neuron_reset_ledger",
                "initialization_record",
                "reset_selection",
            ])
        )
        {
            throw new ArgumentException(
                "reset-neurons requires its complete state, initialization lineage and reset selection."
            );
        }

        HashSet<string> outputs = StateVerbRequestContract.CollectOutputRoles(request, Verb, AdmittedRoles);
        return outputs.SetEquals([
            "next_parameters",
            "next_optimizer_state",
            "next_optimizer_state_tensorpack",
            "next_neuron_reset_ledger",
            "neuron_reset_event",
        ])
            ? configuration
            : throw new ArgumentException(
                "reset-neurons requires four next-state members and its produced neuron_reset_event."
            );
    }
}
