using System;
using System.Collections.Generic;
using System.Globalization;
using Kamerton.Contracts.Configuration;
using Kamerton.Contracts.V1;

namespace Kamerton.RunnerSupport.RequestContracts;

/// <summary>Distinguishes ordinary one-shot train admission from persistent ordinary-session train admission.</summary>
internal enum TrainAdmissionMode
{
    OneShot,
    OrdinarySession,
}

/// <summary>One closed PROTOCOL-001 train sequence; transport order never determines execution order.</summary>
internal sealed class TrainRequestContract
{
    private TrainRequestContract(AdmittedConfiguration configuration, TrainInputPair[] steps, bool hasSequenceControl)
    {
        Configuration = configuration;
        Steps = steps;
        HasSequenceControl = hasSequenceControl;
    }

    internal AdmittedConfiguration Configuration { get; }
    internal IReadOnlyList<TrainInputPair> Steps { get; }
    internal bool HasSequenceControl { get; }

    internal static TrainRequestContract Admit(
        EngineRequest request,
        TrainAdmissionMode mode = TrainAdmissionMode.OneShot
    )
    {
        AdmittedConfiguration configuration = ForwardRequestContract.AdmitConfiguration(request);
        if (
            request.Verb != "train"
            || configuration.OptimizerConfiguration is null
            || configuration.WorkloadConfiguration?.LossIdentity is null
        )
        {
            throw new ArgumentException("train requires an optimizer and a complete loss workload.");
        }

        HashSet<string> shared = [with(StringComparer.Ordinal)];
        SortedDictionary<int, Dictionary<string, ArtifactReference>> steps = [];
        bool hasSequenceControl = false;
        foreach (ArtifactReference input in request.Inputs)
        {
            if (input.Name.StartsWith("step_", StringComparison.Ordinal))
            {
                AddStep(steps, input);
            }
            else if (input.Name == TrainSequenceContract.ControlRole)
            {
                AdmitSequenceControl(input, mode, ref hasSequenceControl);
            }
            else
            {
                TrainStepRequestContract.RequireIdentity(input.Name, input.ContractId, input.MediaType);
                if (!shared.Add(input.Name))
                {
                    throw new ArgumentException("train has a duplicate shared input role.");
                }
            }
        }

        shared.Remove("last_reset_event");
        shared.Remove("parameter_state_report");
        if (
            !shared.SetEquals([
                "parameters",
                "optimizer_state",
                "optimizer_state_tensorpack",
                "neuron_reset_ledger",
                "initialization_record",
                "freeze_selection",
            ])
        )
        {
            throw new ArgumentException("train requires its complete shared state, lineage and freeze selection.");
        }

        StateVerbRequestContract.RequireNextStateOutputs(
            request,
            "train",
            TrainStepRequestContract.VerbName,
            TrainStepRequestContract.AdmittedRoles,
            "train publishes exactly the four final-state members."
        );
        TrainInputPair[] completed = CompleteSteps(steps);
        if (hasSequenceControl)
        {
            TrainSequenceContract.RequireDistinctPairs(completed);
        }
        return new TrainRequestContract(configuration, completed, hasSequenceControl);
    }

    private static void AdmitSequenceControl(
        ArtifactReference input,
        TrainAdmissionMode mode,
        ref bool hasSequenceControl
    )
    {
        if (mode != TrainAdmissionMode.OrdinarySession)
        {
            throw new ArgumentException("train_sequence_control is admitted only in ordinary train sessions.");
        }
        if (input.ContractId != ProtocolConstants.ContractId || input.MediaType != "application/json")
        {
            throw new ArgumentException("train_sequence_control has an invalid artifact identity.");
        }
        hasSequenceControl = true;
    }

    private static void AddStep(
        SortedDictionary<int, Dictionary<string, ArtifactReference>> steps,
        ArtifactReference input
    )
    {
        (int ordinal, string role) = TrainStepInputPairs.ParseStepName(input.Name);
        ForwardRequestContract.RequireTensorPack(input.ContractId, input.MediaType);
        TrainStepInputPairs.Add(steps, ordinal, role, input);
    }

    private static TrainInputPair[] CompleteSteps(SortedDictionary<int, Dictionary<string, ArtifactReference>> steps)
    {
        if (steps.Count == 0)
        {
            throw new ArgumentException("train requires a nonempty sequence.");
        }

        List<TrainInputPair> result = [];
        foreach ((int ordinal, Dictionary<string, ArtifactReference> pair) in steps)
        {
            if (ordinal != result.Count || pair.Count != 2)
            {
                throw new ArgumentException(
                    "train requires contiguous ordinals from zero with one complete input/target pair each."
                );
            }

            result.Add(
                new TrainInputPair(ordinal.ToString("D8", CultureInfo.InvariantCulture), pair["input"], pair["target"])
            );
        }

        return [.. result];
    }
}

internal sealed record TrainInputPair(string Ordinal, ArtifactReference Input, ArtifactReference Target);
