using System;
using System.Text.Json;
using Kamerton.Contracts.V1;

namespace Kamerton.RunnerSupport.Initialization;

/// <summary>The ordinary one-input, two-or-five-output initialization boundary.</summary>
internal static class InitializationRequestContract
{
    private static readonly string[] GraphNames = ["initial_parameters", "initialization_record"];
    private static readonly string[] TrainingNames =
    [
        "initial_parameters",
        "initial_optimizer_state_tensorpack",
        "initialization_record",
        "initial_neuron_reset_ledger",
        "initial_optimizer_state",
    ];

    internal static ReadOnlySpan<string> OutputNames(bool training)
    {
        return training ? TrainingNames : GraphNames;
    }

    /// <summary>Map native failure categories to the existing initialization wire status.</summary>
    internal static (string Status, int Code, string Reason) ClassifyFailure(
        bool invalidRequest,
        bool nonFinite,
        bool executionFailed
    )
    {
        if (invalidRequest)
        {
            return (
                ProtocolConstants.UsageOrConfigurationErrorStatus,
                ProtocolConstants.UsageOrConfigurationErrorExitCode,
                "invalid_request_or_configuration"
            );
        }
        if (nonFinite)
        {
            return (ProtocolConstants.NonFiniteStatus, ProtocolConstants.NonFiniteExitCode, "non_finite");
        }
        return executionFailed
            ? (
                ProtocolConstants.FailedStatus,
                ProtocolConstants.FailedExitCode,
                "initialization_failed_after_admission"
            )
            : (
                ProtocolConstants.IoOrFormatErrorStatus,
                ProtocolConstants.IoOrFormatErrorExitCode,
                "invalid_initialization_input"
            );
    }

    internal static void Validate(EngineRequest request)
    {
        if (
            !request.Configuration.TryGetProperty("optimizer_configuration", out JsonElement optimizer)
            || request.Inputs.Count != 1
        )
        {
            throw new ArgumentException("init requires configuration and one initialization_input.");
        }

        ReadOnlySpan<string> names = OutputNames(optimizer.ValueKind != JsonValueKind.Null);
        if (request.ExpectedOutputs.Count != names.Length)
        {
            throw new ArgumentException("init requires exactly its graph-only or training outputs.");
        }

        Require(request.Inputs[0].Name, "initialization_input");
        Require(request.Inputs[0].ContractId, ProtocolConstants.ContractId);
        Require(request.Inputs[0].MediaType, "application/json");
        for (int index = 0; index < names.Length; index++)
        {
            OutputDeclaration output = request.ExpectedOutputs[index];
            Require(output.Name, names[index]);
            bool tensorPack = output.Name is "initial_parameters" or "initial_optimizer_state_tensorpack";
            Require(
                output.ContractId,
                tensorPack ? "kamerton:tensorpack:1.0"
                    : output.Name == "initialization_record" ? "kamerton:initialization:1.0"
                    : "kamerton:optimizer_state:1.0"
            );
            Require(output.MediaType, tensorPack ? "application/vnd.kamerton.tensorpack.v1" : "application/json");
        }
    }

    private static void Require(string actual, string expected)
    {
        if (!string.Equals(actual, expected, StringComparison.Ordinal))
        {
            throw new ArgumentException($"init artifact identity must be {expected}.");
        }
    }
}
