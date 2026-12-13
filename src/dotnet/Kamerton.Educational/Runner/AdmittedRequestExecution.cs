using System;
using System.IO;
using System.Linq;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.Runner.ApplyOptimizer;
using Kamerton.Educational.Runner.Artifact;
using Kamerton.Educational.Runner.Backward;
using Kamerton.Educational.Runner.Capability;
using Kamerton.Educational.Runner.Forward;
using Kamerton.Educational.Runner.Graph;
using Kamerton.Educational.Runner.Initialization;
using Kamerton.Educational.Runner.Operation;
using Kamerton.Educational.Runner.Reset;
using Kamerton.Educational.Runner.Selftest;
using Kamerton.Educational.Runner.Train;
using Kamerton.Educational.Runner.TrainStep;
using Kamerton.RunnerSupport;
using Kamerton.RunnerSupport.Admission;

namespace Kamerton.Educational.Runner;

/// <summary>Executes only requests that completed caller-controlled admission.</summary>
internal static class AdmittedRequestExecution
{
    internal static int Execute(
        RunnerInvocation invocation,
        EngineRequest request,
        string requestSha256,
        ArtifactPublicationPlan publicationPlan,
        ValidatedExecutionConfiguration execution,
        Func<string, byte[]>? readSelftestResource = null
    )
    {
        try
        {
            // Private prepared composition only; ordinary production registration remains held until installation.
            return request.Verb == "selftest" && readSelftestResource is not null
                ? EducationalSelftestOperation.Execute(
                    request,
                    requestSha256,
                    publicationPlan,
                    execution,
                    readSelftestResource
                )
                : ExecuteOperation(invocation, request, requestSha256, publicationPlan, execution);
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

    private static int ExecuteOperation(
        RunnerInvocation invocation,
        EngineRequest request,
        string requestSha256,
        ArtifactPublicationPlan publicationPlan,
        ValidatedExecutionConfiguration execution
    )
    {
        return request.Verb switch
        {
            "capabilities" => CapabilityQueryOperation.Execute(
                request,
                requestSha256,
                execution,
                invocation,
                publicationPlan
            ),
            "init" => InitializationOperation.Execute(invocation, request, requestSha256, publicationPlan, execution),
            "forward" => ForwardOperation.Execute(invocation, request, requestSha256, publicationPlan, execution),
            "dump-activations" => DumpActivationsOperation.Execute(
                invocation,
                request,
                requestSha256,
                publicationPlan,
                execution
            ),
            "backward" or "backward-from-cache" => BackwardOperation.Execute(
                invocation,
                request,
                requestSha256,
                publicationPlan,
                execution
            ),
            "apply-optimizer" => ApplyOptimizerOperation.Execute(
                invocation,
                request,
                requestSha256,
                publicationPlan,
                execution
            ),
            "reset-neurons" => ResetOperation.Execute(invocation, request, requestSha256, publicationPlan, execution),
            "train-step" => TrainStepOperation.Execute(invocation, request, requestSha256, publicationPlan, execution),
            "train" => TrainOperation.Execute(invocation, request, requestSha256, publicationPlan, execution),
            _ => PublishNotImplemented(request, requestSha256, publicationPlan, execution),
        };
    }

    internal static bool HasUnactivatedDiagnosticCapture(EngineRequest request)
    {
        return request.ExpectedOutputs.Any(output => output.Name == "diagnostic_capture")
            || request.Inputs.Any(input => input.Name == "diagnostic_capture_selection");
    }

    internal static int PublishNotImplemented(
        EngineRequest request,
        string requestSha256,
        ArtifactPublicationPlan publicationPlan,
        ValidatedExecutionConfiguration execution
    )
    {
        PublishReport(publicationPlan, CreateNotImplementedFailure(request, requestSha256, execution));
        return ProtocolConstants.FailedExitCode;
    }

    internal static void PublishReport(ArtifactPublicationPlan publicationPlan, EngineReport report)
    {
        using ArtifactPublicationTransaction transaction = new(publicationPlan, new FileSystemStagedArtifactStore());
        transaction.Commit(report);
    }

    private static EngineReport CreateNotImplementedFailure(
        EngineRequest request,
        string requestSha256,
        ValidatedExecutionConfiguration execution
    )
    {
        return GraphOperationReport.Create(
            request,
            requestSha256,
            execution,
            ProtocolConstants.FailedStatus,
            ProtocolConstants.FailedExitCode,
            [],
            new ProtocolError(
                ProtocolConstants.OperationNotImplementedReasonCode,
                "This educational operation or optional variant is not activated.",
                OperationRouteRegistry.RouteForVerb(request.Verb)
            )
        );
    }
}
