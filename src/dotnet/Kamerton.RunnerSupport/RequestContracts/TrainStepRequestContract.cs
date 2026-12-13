using System;
using System.Collections.Frozen;
using System.Collections.Generic;
using Kamerton.Contracts.Configuration;
using Kamerton.Contracts.V1;

namespace Kamerton.RunnerSupport.RequestContracts;

/// <summary>PROTOCOL-001's closed one-step state, batch, selection and output roles.</summary>
internal sealed class TrainStepRequestContract
{
    internal const string VerbName = "train-step";

    internal static readonly FrozenSet<string> AdmittedRoles = FrozenSet.Create(
        StringComparer.Ordinal,
        "parameters",
        "optimizer_state",
        "optimizer_state_tensorpack",
        "neuron_reset_ledger",
        "initialization_record",
        "last_reset_event",
        "parameter_state_report",
        "input",
        "target",
        "output",
        "backward_output",
        "gradient_snapshot",
        "freeze_selection",
        "diagnostic_capture",
        "diagnostic_capture_selection"
    );

    private TrainStepRequestContract(AdmittedConfiguration configuration, bool captureDiagnostics)
    {
        Configuration = configuration;
        CaptureDiagnostics = captureDiagnostics;
    }

    internal AdmittedConfiguration Configuration { get; }
    internal bool CaptureDiagnostics { get; }

    internal static TrainStepRequestContract Admit(EngineRequest request)
    {
        AdmittedConfiguration configuration = ForwardRequestContract.AdmitConfiguration(request);
        if (
            request.Verb != VerbName
            || configuration.OptimizerConfiguration is null
            || configuration.WorkloadConfiguration?.LossIdentity is null
        )
        {
            throw new ArgumentException("train-step requires an optimizer and a complete loss workload.");
        }

        bool diagnostics = RequireInputs(request);
        RequireOutputs(request, diagnostics);
        return new TrainStepRequestContract(configuration, diagnostics);
    }

    private static bool RequireInputs(EngineRequest request)
    {
        HashSet<string> inputs = StateVerbRequestContract.CollectInputRoles(request, VerbName, AdmittedRoles);
        bool diagnostics = inputs.Remove("diagnostic_capture_selection");
        inputs.Remove("last_reset_event");
        inputs.Remove("parameter_state_report");
        if (
            !inputs.SetEquals([
                "parameters",
                "optimizer_state",
                "optimizer_state_tensorpack",
                "neuron_reset_ledger",
                "initialization_record",
                "input",
                "target",
                "freeze_selection",
            ])
        )
        {
            throw new ArgumentException("train-step requires its complete state, lineage, batch and freeze selection.");
        }

        return diagnostics;
    }

    private static void RequireOutputs(EngineRequest request, bool diagnostics)
    {
        HashSet<string> outputs = StateVerbRequestContract.CollectOutputRoles(request, VerbName, AdmittedRoles);
        if (
            outputs.Remove("diagnostic_capture") != diagnostics
            || !outputs.SetEquals([
                "output",
                "backward_output",
                "gradient_snapshot",
                "next_parameters",
                "next_optimizer_state",
                "next_optimizer_state_tensorpack",
                "next_neuron_reset_ledger",
            ])
        )
        {
            throw new ArgumentException(
                "train-step requires seven outputs and diagnostic capture exactly when selected."
            );
        }
    }

    internal static void RequireIdentity(string role, string contractId, string mediaType)
    {
        StateVerbRequestContract.RequireRoleIdentity(role, contractId, mediaType, VerbName, AdmittedRoles);
    }
}
