using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.Engine;
using Kamerton.Educational.Kernels;
using Kamerton.Educational.Runner.Executions;
using Kamerton.RunnerSupport;
using NonFiniteException = Kamerton.DataTypes.NonFiniteException;

namespace Kamerton.Educational.Runner.Graph;

/// <summary>Ordinary graph outcome taxonomy and the existing closed inline provenance envelope.</summary>
internal static class GraphOperationReport
{
    internal static int StateFailure(
        EngineRequest request,
        string requestSha256,
        ArtifactPublicationPlan plan,
        ValidatedExecutionConfiguration execution,
        Exception error,
        bool numericalExecutionStarted,
        string? sourceStateConfigurationSha256
    )
    {
        string phase = request.Verb switch
        {
            "apply-optimizer" => "optimizer",
            "reset-neurons" => "reset",
            "selftest" => "selftest",
            _ => "training",
        };
        (string status, int exitCode, string reason) =
            request.Verb == "selftest" && error is InvalidOperationException or OptimizerException
                ? (
                    ProtocolConstants.IoOrFormatErrorStatus,
                    ProtocolConstants.IoOrFormatErrorExitCode,
                    "invalid_selftest_artifact"
                )
            : error is OptimizerException or GradientRegistryException
                ? numericalExecutionStarted
                        ? (
                            ProtocolConstants.FailedStatus,
                            ProtocolConstants.FailedExitCode,
                            phase + "_failed_after_admission"
                        )
                    : (
                        ProtocolConstants.IoOrFormatErrorStatus,
                        ProtocolConstants.IoOrFormatErrorExitCode,
                        "invalid_optimizer_artifact"
                    )
            : Classify(error, phase);
        AdmittedRequestExecution.PublishReport(
            plan,
            Create(
                request,
                requestSha256,
                execution,
                status,
                exitCode,
                [],
                new ProtocolError(reason, error.Message),
                sourceStateConfigurationSha256: sourceStateConfigurationSha256
            )
        );
        return exitCode;
    }

    internal static (string Status, int ExitCode, string Reason) Classify(Exception error, string phase)
    {
        return error switch
        {
            OutOfMemoryException => (
                ProtocolConstants.FailedStatus,
                ProtocolConstants.FailedExitCode,
                "allocation_failed"
            ),
            NonFiniteException => (
                ProtocolConstants.NonFiniteStatus,
                ProtocolConstants.NonFiniteExitCode,
                "non_finite"
            ),
            ArgumentException or OperatorException or OverflowException => (
                ProtocolConstants.UsageOrConfigurationErrorStatus,
                ProtocolConstants.UsageOrConfigurationErrorExitCode,
                "invalid_request_or_configuration"
            ),
            InvalidOperationException => (
                ProtocolConstants.FailedStatus,
                ProtocolConstants.FailedExitCode,
                phase + "_failed_after_admission"
            ),
            _ => (
                ProtocolConstants.IoOrFormatErrorStatus,
                ProtocolConstants.IoOrFormatErrorExitCode,
                "invalid_" + phase + "_artifact"
            ),
        };
    }

    internal static EngineReport Create(
        EngineRequest request,
        string requestSha256,
        ValidatedExecutionConfiguration execution,
        string status,
        int exitCode,
        IReadOnlyList<ArtifactReference> outputs,
        ProtocolError? error,
        IReadOnlyList<JsonElement>? snapshots = null,
        JsonElement? updateEvidence = null,
        string? sourceStateConfigurationSha256 = null,
        IReadOnlyList<JsonElement>? trainSteps = null
    )
    {
        JsonElement provenance = Provenance(snapshots, updateEvidence, sourceStateConfigurationSha256, trainSteps);
        return new EngineReport(
            ProtocolConstants.ContractId,
            request.RequestId,
            requestSha256,
            request.Verb,
            status,
            exitCode,
            request.RequestedExecution,
            ExecutionConfigurationMapper.ToProtocol(execution),
            request.Inputs,
            outputs,
            null,
            error,
            null,
            provenance
        );
    }

    internal static JsonElement Provenance(
        IReadOnlyList<JsonElement>? snapshots = null,
        JsonElement? updateEvidence = null,
        string? sourceStateConfigurationSha256 = null,
        IReadOnlyList<JsonElement>? trainSteps = null
    )
    {
        return JsonSerializer.SerializeToElement(
            new
            {
                snapshots = InProtocolOrder(snapshots ?? []),
                train_steps = trainSteps ?? [],
                selftest = (string?)null,
                update_evidence = updateEvidence,
                source_state_configuration_sha256 = sourceStateConfigurationSha256,
            }
        );
    }

    /// <summary>
    /// PROTOCOL-001 lists a report's snapshots by snapshot type, then payload artifact name. Each snapshot type has
    /// one fixed payload artifact name, so the type alone gives that order.
    /// </summary>
    private static JsonElement[] InProtocolOrder(IReadOnlyList<JsonElement> snapshots)
    {
        return
        [
            .. snapshots.OrderBy(
                snapshot => snapshot.GetProperty("snapshot_identity").GetProperty("type").GetString(),
                StringComparer.Ordinal
            ),
        ];
    }
}
