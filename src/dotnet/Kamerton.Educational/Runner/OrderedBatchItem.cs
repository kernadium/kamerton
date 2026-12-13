using System;
using System.IO;
using Kamerton.Educational.Runner.Operation;
using Kamerton.RunnerSupport;

namespace Kamerton.Educational.Runner;

/// <summary>One admitted dotnet_educational request bound only to its registered ordinary dispatch path.</summary>
internal sealed class OrderedBatchItem : IOrderedBatchItem
{
    private OrderedBatchItem(OrderedBatchItemId itemId, RunnerDispatchRequest dispatchRequest)
    {
        ItemId = itemId ?? throw new ArgumentNullException(nameof(itemId));
        DispatchRequest = dispatchRequest ?? throw new ArgumentNullException(nameof(dispatchRequest));
    }

    internal RunnerDispatchRequest DispatchRequest { get; }

    internal OrderedBatchItemId ItemId { get; }

    OrderedBatchItemId IOrderedBatchItem.ItemId => ItemId;

    internal static OrderedBatchItem Admit(OrderedBatchItemId itemId, RunnerDispatchRequest dispatchRequest)
    {
        ArgumentNullException.ThrowIfNull(dispatchRequest);
        if (File.Exists(dispatchRequest.PublicationPlan.ReportDestination))
        {
            throw new OrderedBatchException("Ordered-batch ordinary report destination must be unused at admission.");
        }

        _ = EducationalOperationContractRegistry.Get<RunnerDispatchRequest, int>(
            new OperationContractKey("runner", "dispatch")
        );
        return new OrderedBatchItem(itemId, dispatchRequest);
    }

    OrderedBatchSingleRequestResult IOrderedBatchItem.Execute()
    {
        OperationContract<RunnerDispatchRequest, int> dispatch = EducationalOperationContractRegistry.Get<
            RunnerDispatchRequest,
            int
        >(new OperationContractKey("runner", "dispatch"));
        int exitCode = dispatch.Invoke(DispatchRequest);
        string reportPath = DispatchRequest.PublicationPlan.ReportDestination;
        return OrderedBatchOperations.CapturePublishedReport(exitCode, reportPath);
    }
}
