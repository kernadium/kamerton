using System;
using System.IO;
using Kamerton.Contracts.V1;
using Kamerton.Optimized.Runner.Executions;
using Kamerton.RunnerSupport;
using Kamerton.RunnerSupport.Admission;

namespace Kamerton.Optimized.Runner;

/// <summary>Authenticated aggregate input for dotnet_optimized's admitted runner dispatch path.</summary>
internal sealed class OptimizedRunnerDispatchRequest
{
    internal OptimizedRunnerDispatchRequest(
        RunnerInvocation invocation,
        EngineRequest request,
        string requestSha256,
        ArtifactPublicationPlan publicationPlan,
        ExecutionConfiguration execution
    )
    {
        Invocation = invocation ?? throw new ArgumentNullException(nameof(invocation));
        Request = request ?? throw new ArgumentNullException(nameof(request));
        PublicationPlan = publicationPlan ?? throw new ArgumentNullException(nameof(publicationPlan));
        Execution = OptimizedExecutionConfigurationMapper.ToProtocol(execution);
        RequestSha256 = RunnerRequestBinding.Validate(
            invocation,
            requestSha256,
            request,
            publicationPlan,
            OptimizedOperationRoutes.Verbs
        );
    }

    internal ExecutionConfiguration Execution { get; }

    internal RunnerInvocation Invocation { get; }

    internal ArtifactPublicationPlan PublicationPlan { get; }

    internal EngineRequest Request { get; }

    internal string RequestSha256 { get; }
}

/// <summary>dotnet_optimized-owned adapters for its exact five runner facade operations.</summary>
internal static class OptimizedRegisteredRunnerOperations
{
    internal static EngineRequest ParseRequest(RunnerParseRequestInput request)
    {
        ArgumentNullException.ThrowIfNull(request);
        return RunnerRequestMechanics.ParseRequest(request.Utf8Json);
    }

    internal static int Dispatch(OptimizedRunnerDispatchRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        return OptimizedAdmittedRequestExecution.Execute(request);
    }

    internal static OrderedBatchResult RunOrderedBatch(RunOrderedBatchRequest request)
    {
        return OrderedBatchOperations.RunOrderedBatch(request);
    }

    internal static OrderedBatchCancellationReceipt Cancel(OrderedBatchCancellationRequest request)
    {
        return OrderedBatchOperations.Cancel(request);
    }

    internal static RunnerOperationCompletion PublishArtifacts(RunnerPublishArtifactsRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        OptimizedAdmittedRequestExecution.PublishReport(request.PublicationPlan, request.Report);
        return RunnerOperationCompletion.Completed;
    }
}

/// <summary>One admitted dotnet_optimized request bound only to dotnet_optimized's ordinary dispatch adapter.</summary>
internal sealed class OptimizedOrderedBatchItem : IOrderedBatchItem
{
    private OptimizedOrderedBatchItem(OrderedBatchItemId itemId, OptimizedRunnerDispatchRequest dispatchRequest)
    {
        ItemId = itemId ?? throw new ArgumentNullException(nameof(itemId));
        DispatchRequest = dispatchRequest ?? throw new ArgumentNullException(nameof(dispatchRequest));
    }

    internal OptimizedRunnerDispatchRequest DispatchRequest { get; }

    internal OrderedBatchItemId ItemId { get; }

    OrderedBatchItemId IOrderedBatchItem.ItemId => ItemId;

    internal static OptimizedOrderedBatchItem Admit(
        OrderedBatchItemId itemId,
        OptimizedRunnerDispatchRequest dispatchRequest
    )
    {
        ArgumentNullException.ThrowIfNull(dispatchRequest);
        return !File.Exists(dispatchRequest.PublicationPlan.ReportDestination)
            ? new OptimizedOrderedBatchItem(itemId, dispatchRequest)
            : throw new OrderedBatchException("Ordered-batch ordinary report destination must be unused at admission.");
    }

    OrderedBatchSingleRequestResult IOrderedBatchItem.Execute()
    {
        int exitCode = OptimizedRegisteredRunnerOperations.Dispatch(DispatchRequest);
        string reportPath = DispatchRequest.PublicationPlan.ReportDestination;
        return OrderedBatchOperations.CapturePublishedReport(exitCode, reportPath);
    }
}
