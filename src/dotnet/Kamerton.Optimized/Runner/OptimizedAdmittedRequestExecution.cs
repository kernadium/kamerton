using System;
using System.IO;
using System.Linq;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.Optimized.Runner.ApplyOptimizer;
using Kamerton.Optimized.Runner.Artifact;
using Kamerton.Optimized.Runner.Backward;
using Kamerton.Optimized.Runner.Capability;
using Kamerton.Optimized.Runner.Forward;
using Kamerton.Optimized.Runner.Initialization;
using Kamerton.Optimized.Runner.Reset;
using Kamerton.Optimized.Runner.Selftest;
using Kamerton.Optimized.Runner.Train;
using Kamerton.Optimized.Runner.Training;
using Kamerton.Optimized.Runner.TrainStep;
using Kamerton.RunnerSupport;

namespace Kamerton.Optimized.Runner;

/// <summary>dotnet_optimized-owned dispatch and report publication for caller-admitted requests.</summary>
internal static class OptimizedAdmittedRequestExecution
{
    internal static int Execute(
        OptimizedRunnerDispatchRequest dispatchRequest,
        Func<string, byte[]>? readSelftestResource = null
    )
    {
        ArgumentNullException.ThrowIfNull(dispatchRequest);
        try
        {
            return dispatchRequest.Request.Verb switch
            {
                "init" => InitializationOperation.Execute(dispatchRequest),
                "capabilities" => OptimizedCapabilityQueryOperation.Execute(dispatchRequest),
                // Private prepared composition only; ordinary production registration remains held until installation.
                "selftest" when readSelftestResource is not null => OptimizedSelftestOperation.Execute(
                    dispatchRequest,
                    readSelftestResource
                ),
                _ => ExecuteNumericalOperation(dispatchRequest),
            };
        }
        catch (JsonException)
        {
            return ProtocolConstants.IoOrFormatErrorExitCode;
        }
        catch (IOException)
        {
            return ProtocolConstants.IoOrFormatErrorExitCode;
        }
        catch (UnauthorizedAccessException)
        {
            return ProtocolConstants.IoOrFormatErrorExitCode;
        }
    }

    private static int ExecuteNumericalOperation(OptimizedRunnerDispatchRequest dispatch)
    {
        return dispatch.Request.Verb switch
        {
            "forward" => OptimizedForwardOperation.Execute(dispatch),
            "backward" or "backward-from-cache" => OptimizedBackwardOperation.Execute(dispatch),
            "dump-activations" => OptimizedDumpActivationsOperation.Execute(dispatch),
            "apply-optimizer" => OptimizedApplyOptimizerOperation.Execute(dispatch),
            "train-step" => OptimizedTrainStepOperation.Execute(dispatch),
            "train" => OptimizedTrainOperation.Execute(dispatch),
            "reset-neurons" => OptimizedResetOperation.Execute(dispatch),
            _ => PublishNotImplemented(dispatch),
        };
    }

    internal static bool HasUnactivatedDiagnosticCapture(EngineRequest request) =>
        request.Inputs.Any(input => input.Name == "diagnostic_capture_selection");

    internal static void PublishReport(ArtifactPublicationPlan publicationPlan, EngineReport report)
    {
        using ArtifactPublicationTransaction transaction = new(publicationPlan, new FileSystemStagedArtifactStore());
        transaction.Commit(report);
    }

    internal static int PublishNotImplemented(OptimizedRunnerDispatchRequest dispatchRequest)
    {
        PublishReport(dispatchRequest.PublicationPlan, CreateNotImplementedFailure(dispatchRequest));
        return ProtocolConstants.FailedExitCode;
    }

    private static EngineReport CreateNotImplementedFailure(OptimizedRunnerDispatchRequest dispatchRequest)
    {
        EngineRequest request = dispatchRequest.Request;
        return new EngineReport(
            ProtocolConstants.ContractId,
            request.RequestId,
            dispatchRequest.RequestSha256,
            request.Verb,
            ProtocolConstants.FailedStatus,
            ProtocolConstants.FailedExitCode,
            request.RequestedExecution,
            dispatchRequest.Execution,
            request.Inputs,
            [],
            null,
            new ProtocolError(
                ProtocolConstants.OperationNotImplementedReasonCode,
                "The optimized engine has not admitted this protocol operation yet.",
                OptimizedOperationRoutes.RouteForVerb(request.Verb)
            ),
            null,
            OptimizedTrainingReport.Provenance()
        );
    }
}
