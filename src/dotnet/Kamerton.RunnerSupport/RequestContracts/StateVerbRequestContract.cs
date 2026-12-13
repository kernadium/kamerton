using System;
using System.Collections.Frozen;
using System.Collections.Generic;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;

namespace Kamerton.RunnerSupport.RequestContracts;

/// <summary>Shared closed artifact-role admission for educational state-lineage verbs.</summary>
internal static class StateVerbRequestContract
{
    internal const string NextPrefix = "next_";

    internal static readonly string[] NextStateOutputs =
    [
        "next_parameters",
        "next_optimizer_state",
        "next_optimizer_state_tensorpack",
        "next_neuron_reset_ledger",
    ];

    internal static HashSet<string> CollectInputRoles(
        EngineRequest request,
        string verb,
        FrozenSet<string> admittedRoles
    )
    {
        HashSet<string> names = [with(StringComparer.Ordinal)];
        foreach (ArtifactReference input in request.Inputs)
        {
            RequireRoleIdentity(input.Name, input.ContractId, input.MediaType, verb, admittedRoles);
            if (!names.Add(input.Name))
            {
                throw new ArgumentException($"{verb} has duplicate input roles.");
            }
        }

        return names;
    }

    internal static HashSet<string> CollectOutputRoles(
        EngineRequest request,
        string verb,
        FrozenSet<string> admittedRoles
    )
    {
        HashSet<string> outputs = [with(StringComparer.Ordinal)];
        foreach (OutputDeclaration output in request.ExpectedOutputs)
        {
            string role = output.Name.StartsWith(NextPrefix, StringComparison.Ordinal)
                ? output.Name[NextPrefix.Length..]
                : output.Name;
            RequireRoleIdentity(role, output.ContractId, output.MediaType, verb, admittedRoles);
            if (!outputs.Add(output.Name))
            {
                throw new ArgumentException($"{verb} has duplicate output roles.");
            }
        }

        return outputs;
    }

    internal static void RequireNextStateOutputs(
        EngineRequest request,
        string verb,
        string roleValidationVerb,
        FrozenSet<string> admittedRoles,
        string incompleteOutputsMessage
    )
    {
        HashSet<string> outputs = [with(StringComparer.Ordinal)];
        foreach (OutputDeclaration output in request.ExpectedOutputs)
        {
            if (!output.Name.StartsWith(NextPrefix, StringComparison.Ordinal) || !outputs.Add(output.Name))
            {
                throw new ArgumentException($"{verb} has an unknown or duplicate output role.");
            }

            RequireRoleIdentity(
                output.Name[NextPrefix.Length..],
                output.ContractId,
                output.MediaType,
                roleValidationVerb,
                admittedRoles
            );
        }

        if (!outputs.SetEquals(NextStateOutputs))
        {
            throw new ArgumentException(incompleteOutputsMessage);
        }
    }

    internal static void RequireRoleIdentity(
        string role,
        string contractId,
        string mediaType,
        string verb,
        FrozenSet<string> admittedRoles
    )
    {
        if (!admittedRoles.Contains(role))
        {
            throw new ArgumentException($"{verb} has an unknown artifact role.");
        }

        if (TryGetJsonContractId(role, out string? expectedContractId))
        {
            if (contractId != expectedContractId || mediaType != "application/json")
            {
                throw new ArgumentException($"{verb} artifact has the wrong contract or media type.");
            }

            return;
        }

        ForwardRequestContract.RequireTensorPack(contractId, mediaType);
    }

    private static bool TryGetJsonContractId(string role, out string? expectedContractId)
    {
        expectedContractId = role switch
        {
            "optimizer_state" or "neuron_reset_ledger" => "kamerton:optimizer_state:1.0",
            "initialization_record" => InitializationRecord.ContractId,
            "last_reset_event"
            or "parameter_state_report"
            or "gradient_snapshot_report"
            or "freeze_selection"
            or "reset_selection"
            or "neuron_reset_event"
            or "diagnostic_capture_selection" => ProtocolConstants.ContractId,
            _ => null,
        };
        return expectedContractId is not null;
    }
}
