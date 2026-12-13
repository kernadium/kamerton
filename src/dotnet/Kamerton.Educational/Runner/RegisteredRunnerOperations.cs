using System;
using Kamerton.Contracts.V1;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.Runner.Operation;
using Kamerton.RunnerSupport;
using Kamerton.RunnerSupport.Admission;

namespace Kamerton.Educational.Runner;

/// <summary>Authenticated aggregate input for the existing admitted runner dispatch path.</summary>
internal sealed class RunnerDispatchRequest
{
    internal RunnerDispatchRequest(
        RunnerInvocation invocation,
        EngineRequest request,
        string requestSha256,
        ArtifactPublicationPlan publicationPlan,
        ValidatedExecutionConfiguration execution
    )
    {
        Invocation = invocation ?? throw new ArgumentNullException(nameof(invocation));
        Request = request ?? throw new ArgumentNullException(nameof(request));
        PublicationPlan = publicationPlan ?? throw new ArgumentNullException(nameof(publicationPlan));
        Execution = execution ?? throw new ArgumentNullException(nameof(execution));
        RequestSha256 = RunnerRequestBinding.Validate(
            invocation,
            requestSha256,
            request,
            publicationPlan,
            OperationRouteRegistry.Verbs
        );
    }

    internal ValidatedExecutionConfiguration Execution { get; }

    internal RunnerInvocation Invocation { get; }

    internal ArtifactPublicationPlan PublicationPlan { get; }

    internal EngineRequest Request { get; }

    internal string RequestSha256 { get; }
}

/// <summary>Typed adapters binding existing runner operations to registry contracts.</summary>
internal static class RegisteredRunnerOperations
{
    internal static EngineRequest ParseRequest(RunnerParseRequestInput request)
    {
        ArgumentNullException.ThrowIfNull(request);
        return RunnerRequestMechanics.ParseRequest(request.Utf8Json);
    }

    internal static int Dispatch(RunnerDispatchRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        return AdmittedRequestExecution.Execute(
            request.Invocation,
            request.Request,
            request.RequestSha256,
            request.PublicationPlan,
            request.Execution
        );
    }

    internal static RunnerOperationCompletion PublishArtifacts(RunnerPublishArtifactsRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        AdmittedRequestExecution.PublishReport(request.PublicationPlan, request.Report);
        return RunnerOperationCompletion.Completed;
    }
}
