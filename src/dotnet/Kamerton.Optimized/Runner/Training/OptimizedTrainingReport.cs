using System;
using System.Collections.Generic;
using System.IO;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Optimized.Engine.Parameter;
using Kamerton.Optimized.Kernels.Kernel;
using NonFiniteException = Kamerton.DataTypes.NonFiniteException;

namespace Kamerton.Optimized.Runner.Training;

/// <summary>Existing closed training provenance and failure taxonomy, with no tolerance verdict.</summary>
internal static class OptimizedTrainingReport
{
    /// <summary>Preserves the existing failure boundary of reset, apply-optimizer and train-step only.</summary>
    internal static bool IsStateVerbFailure(Exception error)
    {
        return error
            is ArgumentException
                or NonFiniteException
                or IOException
                or InvalidDataException
                or JsonException
                or UnauthorizedAccessException
                or OverflowException
                or InvalidOperationException
                or KeyNotFoundException
                or OptimizerException;
    }

    internal static EngineReport Create(
        OptimizedRunnerDispatchRequest dispatch,
        string status,
        int exitCode,
        IReadOnlyList<ArtifactReference> outputs,
        ProtocolError? error = null,
        IReadOnlyList<JsonElement>? snapshots = null,
        JsonElement? updateEvidence = null,
        string? sourceStateConfigurationSha256 = null,
        IReadOnlyList<JsonElement>? trainSteps = null
    )
    {
        JsonElement provenance = Provenance(snapshots, updateEvidence, sourceStateConfigurationSha256, trainSteps);
        EngineRequest request = dispatch.Request;
        return new EngineReport(
            ProtocolConstants.ContractId,
            request.RequestId,
            dispatch.RequestSha256,
            request.Verb,
            status,
            exitCode,
            request.RequestedExecution,
            dispatch.Execution,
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
                snapshots = snapshots ?? [],
                train_steps = trainSteps ?? [],
                selftest = (string?)null,
                update_evidence = updateEvidence,
                source_state_configuration_sha256 = sourceStateConfigurationSha256,
            }
        );
    }

    internal static int Failure(
        OptimizedRunnerDispatchRequest dispatch,
        Exception error,
        bool numericalExecutionStarted,
        string? sourceStateConfigurationSha256 = null
    )
    {
        string lifecycle = CacheLifecycleMessage(dispatch.Request.Verb, numericalExecutionStarted);
        if (error is KernelException { Code: KernelException.SimdUnavailable })
        {
            return RefuseSimd(dispatch, error.Message + lifecycle, sourceStateConfigurationSha256);
        }

        string operation = FailureOperation(dispatch.Request.Verb);
        (string status, int exit, string reason) = error switch
        {
            MaterializationCapacityException or OutOfMemoryException => (
                ProtocolConstants.FailedStatus,
                ProtocolConstants.FailedExitCode,
                "allocation_failed"
            ),
            NonFiniteException or KernelException { Code: KernelException.NonFinite } => (
                ProtocolConstants.NonFiniteStatus,
                3,
                "non_finite"
            ),
            OptimizerException
            or KernelException
            or InvalidOperationException when dispatch.Request.Verb == "selftest" => (
                ProtocolConstants.IoOrFormatErrorStatus,
                ProtocolConstants.IoOrFormatErrorExitCode,
                "invalid_selftest_artifact"
            ),
            OptimizerException when numericalExecutionStarted => (
                ProtocolConstants.FailedStatus,
                1,
                operation + "_failed_after_admission"
            ),
            OptimizerException => (ProtocolConstants.IoOrFormatErrorStatus, 4, "invalid_optimizer_artifact"),
            ArgumentException or OverflowException => (
                ProtocolConstants.UsageOrConfigurationErrorStatus,
                2,
                "invalid_request_or_configuration"
            ),
            InvalidOperationException => (ProtocolConstants.FailedStatus, 1, operation + "_failed_after_admission"),
            _ => (ProtocolConstants.IoOrFormatErrorStatus, 4, "invalid_" + operation + "_artifact"),
        };
        OptimizedAdmittedRequestExecution.PublishReport(
            dispatch.PublicationPlan,
            Create(
                dispatch,
                status,
                exit,
                [],
                new ProtocolError(reason, error.Message + lifecycle),
                sourceStateConfigurationSha256: sourceStateConfigurationSha256
            )
        );
        return exit;
    }

    private static string CacheLifecycleMessage(string verb, bool numericalExecutionStarted)
    {
        return verb != "backward-from-cache" ? string.Empty
            : numericalExecutionStarted
                ? " Numerical backward execution began; this invocation's cache authority was consumed. Execute forward again before retrying backward."
            : " Numerical backward execution did not begin; cache authority is unchanged.";
    }

    private static string FailureOperation(string verb)
    {
        return verb switch
        {
            "backward" or "backward-from-cache" => "backward",
            "dump-activations" => "cache",
            "reset-neurons" => "reset",
            "apply-optimizer" => "optimizer",
            "selftest" => "selftest",
            _ => "training",
        };
    }

    private static int RefuseSimd(
        OptimizedRunnerDispatchRequest dispatch,
        string message,
        string? sourceStateConfigurationSha256
    )
    {
        CapabilityPredicateRegistration predicate = CapabilityRegistry.DotNetOptimizedVectorInstructionRoutePresent;
        EngineReport baseReport = Create(
            dispatch,
            ProtocolConstants.CapabilityRefusedStatus,
            5,
            [],
            sourceStateConfigurationSha256: sourceStateConfigurationSha256
        );
        EngineReport report = new(
            baseReport.ContractId,
            baseReport.RequestId,
            baseReport.RequestSha256,
            baseReport.Verb,
            baseReport.Status,
            baseReport.ExitCode,
            baseReport.RequestedExecution,
            baseReport.ResolvedExecution,
            baseReport.Inputs,
            [],
            new CapabilityRefusal(predicate.UnsupportedReasonCode, message, predicate.PredicateId, false),
            null,
            null,
            baseReport.Provenance
        );
        OptimizedAdmittedRequestExecution.PublishReport(dispatch.PublicationPlan, report);
        return 5;
    }
}
