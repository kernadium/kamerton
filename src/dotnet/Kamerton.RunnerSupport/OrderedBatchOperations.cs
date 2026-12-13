using System;
using System.Collections.Generic;
using System.Collections.ObjectModel;
using System.IO;
using System.Threading;
using Kamerton.Contracts.V1;

namespace Kamerton.RunnerSupport;

/// <summary>Versioned finite resource bound for the resident ordered batch loop.</summary>
internal static class OrderedBatchContract
{
    internal const string ContractId = "kamerton:ordered-batch:1.0";
    internal const int MaximumItemCount = 1024;
}

/// <summary>Strong stable identity retained for every executed, stopped, or cancelled item.</summary>
internal sealed record OrderedBatchItemId
{
    internal OrderedBatchItemId(string value)
    {
        if (string.IsNullOrEmpty(value) || value.Length > 128 || !IsIdentifier(value))
        {
            throw new OrderedBatchException("Ordered-batch item identity must be 1-128 validated ASCII characters.");
        }

        Value = value;
    }

    internal string Value { get; }

    public override string ToString()
    {
        return Value;
    }

    private static bool IsIdentifier(string value)
    {
        foreach (char character in value)
        {
            if (
                character
                is not (>= 'A' and <= 'Z')
                    and not (>= 'a' and <= 'z')
                    and not (>= '0' and <= '9')
                    and not ('.' or '_' or ':' or '-')
            )
            {
                return false;
            }
        }

        return true;
    }
}

/// <summary>Exact immutable single-request bytes returned unchanged by batch execution.</summary>
internal sealed class OrderedBatchSingleRequestResult
{
    private readonly byte[] reportBytes;

    internal OrderedBatchSingleRequestResult(int exitCode, bool reportPublished, ReadOnlySpan<byte> reportBytes)
    {
        if (!IsProtocolExitCode(exitCode) || reportPublished != !reportBytes.IsEmpty)
        {
            throw new OrderedBatchException(
                "Single-request result must preserve its closed exit and exact report presence."
            );
        }

        ExitCode = exitCode;
        ReportPublished = reportPublished;
        this.reportBytes = reportBytes.ToArray();
    }

    internal int ExitCode { get; }

    internal bool Succeeded => ExitCode == ProtocolConstants.SuccessExitCode;

    internal ReadOnlyMemory<byte> ReportBytes => reportBytes;

    internal bool ReportPublished { get; }

    private static bool IsProtocolExitCode(int exitCode)
    {
        return exitCode
            is ProtocolConstants.SuccessExitCode
                or ProtocolConstants.FailedExitCode
                or ProtocolConstants.UsageOrConfigurationErrorExitCode
                or ProtocolConstants.NonFiniteExitCode
                or ProtocolConstants.IoOrFormatErrorExitCode
                or ProtocolConstants.CapabilityRefusedExitCode;
    }
}

/// <summary>Engine-owned item adapter consumed by the backend-free batch state machine.</summary>
internal interface IOrderedBatchItem
{
    OrderedBatchItemId ItemId { get; }

    OrderedBatchSingleRequestResult Execute();
}

/// <summary>Finite captured request for one strictly ordered resident batch.</summary>
internal sealed class OrderedBatchRequest
{
    private readonly ReadOnlyCollection<IOrderedBatchItem> items;

    internal OrderedBatchRequest(IReadOnlyList<IOrderedBatchItem> items)
    {
        ArgumentNullException.ThrowIfNull(items);
        if (items.Count is < 1 or > OrderedBatchContract.MaximumItemCount)
        {
            throw new OrderedBatchException(
                "Ordered batch must be nonempty and within its versioned registry item bound."
            );
        }

        IOrderedBatchItem[] captured = new IOrderedBatchItem[items.Count];
        HashSet<OrderedBatchItemId> identities = [];
        for (int index = 0; index < captured.Length; index++)
        {
            IOrderedBatchItem item = items[index]
                ?? throw new OrderedBatchException("Ordered batch item cannot be null.");
            if (!identities.Add(item.ItemId))
            {
                throw new OrderedBatchException("Ordered-batch item identities must be unique within one request.");
            }

            captured[index] = item;
        }

        this.items = Array.AsReadOnly(captured);
    }

    internal IReadOnlyList<IOrderedBatchItem> Items => items;
}

/// <summary>Closed per-item disposition for ordered-batch v1.</summary>
internal enum OrderedBatchItemDisposition
{
    ExecutedSuccess,
    ExecutedFailure,
    NotRunAfterFailure,
    CancelledBeforeExecution,
}

/// <summary>One identity-preserving item outcome.</summary>
internal sealed record OrderedBatchItemResult
{
    internal OrderedBatchItemResult(
        OrderedBatchItemId itemId,
        OrderedBatchItemDisposition disposition,
        OrderedBatchSingleRequestResult? singleRequestResult
    )
    {
        ItemId = itemId ?? throw new ArgumentNullException(nameof(itemId));
        bool executed =
            disposition is OrderedBatchItemDisposition.ExecutedSuccess or OrderedBatchItemDisposition.ExecutedFailure;
        if (
            executed != (singleRequestResult is not null)
            || disposition == OrderedBatchItemDisposition.ExecutedSuccess && !singleRequestResult!.Succeeded
            || disposition == OrderedBatchItemDisposition.ExecutedFailure && singleRequestResult!.Succeeded
        )
        {
            throw new OrderedBatchException("Ordered-batch disposition disagrees with its single-request result.");
        }

        Disposition = disposition;
        SingleRequestResult = singleRequestResult;
    }

    internal OrderedBatchItemDisposition Disposition { get; }

    internal OrderedBatchItemId ItemId { get; }

    internal OrderedBatchSingleRequestResult? SingleRequestResult { get; }
}

/// <summary>Complete immutable result with exactly one identity-preserving row per request item.</summary>
internal sealed class OrderedBatchResult
{
    private readonly ReadOnlyCollection<OrderedBatchItemResult> items;

    internal OrderedBatchResult(OrderedBatchItemResult[] items)
    {
        ArgumentNullException.ThrowIfNull(items);
        OrderedBatchItemResult[] captured = (OrderedBatchItemResult[])items.Clone();
        foreach (OrderedBatchItemResult? item in captured)
        {
            if (item is null)
            {
                throw new OrderedBatchException("Ordered-batch results must preserve every requested item identity.");
            }
        }

        this.items = Array.AsReadOnly(captured);
    }

    internal IReadOnlyList<OrderedBatchItemResult> Items => items;
}

/// <summary>Atomic cooperative signal observed only at ordered-batch item boundaries.</summary>
internal sealed class OrderedBatchCancellationSource
{
    private int cancellationRequested;

    internal bool IsCancellationRequested => Volatile.Read(ref cancellationRequested) != 0;

    internal bool RequestCancellation()
    {
        return Interlocked.Exchange(ref cancellationRequested, 1) != 0;
    }
}

/// <summary>Typed request and receipt for runner.cancel.</summary>
internal sealed record OrderedBatchCancellationRequest(OrderedBatchCancellationSource CancellationSource);

internal sealed record OrderedBatchCancellationReceipt(bool WasAlreadyRequested, bool IsCancellationRequested);

/// <summary>Typed compound input for runner.run_ordered_batch.</summary>
internal sealed record RunOrderedBatchRequest(
    OrderedBatchRequest Batch,
    OrderedBatchCancellationSource CancellationSource
);

/// <summary>Stop-first strictly ordered execution and between-item cancellation operations.</summary>
internal static class OrderedBatchOperations
{
    /// <summary>
    /// Captures an already-dispatched item's ordinary report without entering the batch state machine.
    /// </summary>
    internal static OrderedBatchSingleRequestResult CapturePublishedReport(int exitCode, string reportPath)
    {
        try
        {
            bool reportPublished = File.Exists(reportPath);
            byte[] reportBytes = reportPublished ? File.ReadAllBytes(reportPath) : [];
            return new OrderedBatchSingleRequestResult(exitCode, reportPublished, reportBytes);
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException)
        {
            return new OrderedBatchSingleRequestResult(
                ProtocolConstants.IoOrFormatErrorExitCode,
                reportPublished: false,
                reportBytes: []
            );
        }
    }

    internal static OrderedBatchResult RunOrderedBatch(RunOrderedBatchRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        return RunOrderedBatch(request.Batch, request.CancellationSource);
    }

    internal static OrderedBatchResult RunOrderedBatch(
        OrderedBatchRequest request,
        OrderedBatchCancellationSource cancellationSource
    )
    {
        ArgumentNullException.ThrowIfNull(request);
        ArgumentNullException.ThrowIfNull(cancellationSource);
        OrderedBatchItemResult[] results = new OrderedBatchItemResult[request.Items.Count];
        for (int itemIndex = 0; itemIndex < request.Items.Count; itemIndex++)
        {
            if (cancellationSource.IsCancellationRequested)
            {
                FillRemaining(request.Items, results, itemIndex, OrderedBatchItemDisposition.CancelledBeforeExecution);
                break;
            }

            IOrderedBatchItem item = request.Items[itemIndex];
            OrderedBatchSingleRequestResult singleResult = item.Execute();
            results[itemIndex] = new OrderedBatchItemResult(
                item.ItemId,
                singleResult.Succeeded
                    ? OrderedBatchItemDisposition.ExecutedSuccess
                    : OrderedBatchItemDisposition.ExecutedFailure,
                singleResult
            );
            if (!singleResult.Succeeded)
            {
                FillRemaining(request.Items, results, itemIndex + 1, OrderedBatchItemDisposition.NotRunAfterFailure);
                break;
            }
        }

        return new OrderedBatchResult(results);
    }

    internal static OrderedBatchCancellationReceipt Cancel(OrderedBatchCancellationRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        ArgumentNullException.ThrowIfNull(request.CancellationSource);
        bool alreadyRequested = request.CancellationSource.RequestCancellation();
        return new OrderedBatchCancellationReceipt(
            alreadyRequested,
            request.CancellationSource.IsCancellationRequested
        );
    }

    private static void FillRemaining(
        IReadOnlyList<IOrderedBatchItem> requestItems,
        Span<OrderedBatchItemResult> results,
        int start,
        OrderedBatchItemDisposition disposition
    )
    {
        for (int itemIndex = start; itemIndex < requestItems.Count; itemIndex++)
        {
            results[itemIndex] = new OrderedBatchItemResult(
                requestItems[itemIndex].ItemId,
                disposition,
                singleRequestResult: null
            );
        }
    }
}

/// <summary>Typed ordered-batch contract or execution failure.</summary>
internal sealed class OrderedBatchException : Exception
{
    internal OrderedBatchException(string message)
        : base(message) { }
}
