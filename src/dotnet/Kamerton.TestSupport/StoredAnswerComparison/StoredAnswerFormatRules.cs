using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;

namespace Kamerton.TestSupport.StoredAnswerComparison;

/// <summary>
/// Shared stored-answer scenario format rules: route selection by numeric mode, phase-to-parameter
/// artifact naming, canonical forward/backward role names, ordered forward-role filtering, and
/// checkpoint member packaging. Engine execution and tensor capture stay local to each runner.
/// </summary>
internal static class StoredAnswerFormatRules
{
    internal const string FinalNormalizationRole = "final_normalization";
    internal const string InputGradientRole = "input_gradient";
    internal const string LossRole = "loss";

    internal static ExecutionConfiguration SelectRoute(
        string numericMode,
        ExecutionConfiguration float32Route,
        ExecutionConfiguration bfloat16Route
    )
    {
        if (string.Equals(numericMode, "bf16", StringComparison.Ordinal))
        {
            return bfloat16Route;
        }

        if (string.Equals(numericMode, "fp32", StringComparison.Ordinal))
        {
            return float32Route;
        }

        throw new InvalidDataException($"Unsupported scenario numeric mode: {numericMode}.");
    }

    internal static string StartingParameterRole(string phaseId)
    {
        if (string.Equals(phaseId, "phase01", StringComparison.Ordinal))
        {
            return "initial_parameters";
        }

        return $"{phaseId}_starting_parameters";
    }

    internal static string BlockNormalizedRole(int blockNumber)
    {
        return BlockPrefix(blockNumber) + "normalized";
    }

    internal static string BlockGateProjectionRole(int blockNumber)
    {
        return BlockPrefix(blockNumber) + "gate_projection";
    }

    internal static string BlockNextResidualStreamRole(int blockNumber)
    {
        return BlockPrefix(blockNumber) + "next_residual_stream";
    }

    internal static string OutputRole(WorkloadConfiguration workload)
    {
        if (workload.LossIdentity == LossIdentity.SoftmaxCrossEntropy)
        {
            return "logits";
        }

        return "prediction";
    }

    internal static List<TRecord> SelectObservedForward<TRecord>(
        IReadOnlyList<string> persistedRoles,
        IReadOnlyDictionary<string, TRecord> availableForward
    )
    {
        List<TRecord> selected = [with(persistedRoles.Count)];
        foreach (string roleName in persistedRoles)
        {
            if (!availableForward.TryGetValue(roleName, out TRecord? observed))
            {
                throw new InvalidDataException($"Engine forward capture omitted mandatory role {roleName}.");
            }

            selected.Add(observed);
        }

        return selected;
    }

    internal static CanonicalOptimizerMembers ReadCheckpointMembers(
        Stream parameters,
        Stream optimizerDescriptor,
        Stream optimizerState,
        Stream generationLedger
    )
    {
        return new CanonicalOptimizerMembers(
            StoredAnswerCaseCatalog.ReadAllBytes(parameters),
            StoredAnswerCaseCatalog.ReadAllBytes(optimizerDescriptor),
            StoredAnswerCaseCatalog.ReadAllBytes(optimizerState),
            StoredAnswerCaseCatalog.ReadAllBytes(generationLedger)
        );
    }

    private static string BlockPrefix(int blockNumber)
    {
        return "blocks." + blockNumber.ToString("D8", CultureInfo.InvariantCulture) + ".";
    }
}
