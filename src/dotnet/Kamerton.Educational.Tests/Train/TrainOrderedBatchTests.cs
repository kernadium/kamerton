using System.IO;
using System.Text.Json;
using System.Threading.Tasks;
using Kamerton.Educational.Runner;
using Kamerton.Educational.Tests.ApplyOptimizer;
using Kamerton.Educational.Tests.Backward;
using Kamerton.RunnerSupport;
using Xunit;

namespace Kamerton.Educational.Tests.Train;

/// <summary>
/// Real train dispatch retains the resident envelope's existing between-request cancellation semantics.
/// </summary>
public sealed class TrainOrderedBatchTests
{
    /// <summary>
    /// Cancelling the resident envelope after a real train commits does not fabricate cancellation inside train.
    /// </summary>
    [Fact]
    public async Task ShouldContinueFromCommittedTrainWhenResidentBatchIsCancelledBetweenRequests()
    {
        // Given: Real admitted train items and a test boundary that requests cancellation only after ordinary dispatch
        // returns.
        using ApplyOptimizerTestContext source = new();
        using TrainOperationTestContext first = new(source);
        using TrainOperationTestContext later = new(source);
        OrderedBatchCancellationSource cancellation = new();
        IOrderedBatchItem actual = OrderedBatchItem.Admit(new OrderedBatchItemId("first"), first.AdmitDispatch());
        OrderedBatchRequest request = new([
            new CancelAfterTrain(actual, cancellation),
            OrderedBatchItem.Admit(new OrderedBatchItemId("later"), later.AdmitDispatch()),
        ]);

        // When: The first train actually commits, cancellation stops the next item, and that request then explicitly
        // resumes the produced state.
        OrderedBatchResult result = OrderedBatchOperations.RunOrderedBatch(request, cancellation);
        Assert.False(File.Exists(later.Context.ReportPath));
        later.ContinueFrom(first.Context);
        BackwardCacheTestContext.RequireSuccess(later.Context, await later.Run());

        // Then: The first report is retained, the cancelled item has no invented exit, and continuation advances count
        // one to two.
        Assert.Equal(OrderedBatchItemDisposition.ExecutedSuccess, result.Items[0].Disposition);
        Assert.Equal(
            File.ReadAllBytes(first.Context.ReportPath),
            result.Items[0].SingleRequestResult!.ReportBytes.ToArray()
        );
        Assert.Equal(OrderedBatchItemDisposition.CancelledBeforeExecution, result.Items[1].Disposition);
        Assert.Null(result.Items[1].SingleRequestResult);
        using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(later.Context.ReportPath));
        _ = TrainOperationTests.RequireTrainReport(report.RootElement, "1", "2", 1);
    }

    /// <summary>A train failure uses the existing stop-first rule and preserves later request identities.</summary>
    [Fact]
    public void ShouldLeaveLaterTrainUnexecutedWhenAnEarlierTrainFails()
    {
        // Given: A finite later-step overflow in the first train, followed by another valid admitted train.
        using ApplyOptimizerTestContext source = new();
        using TrainOperationTestContext first = new(source, 2);
        using TrainOperationTestContext later = new(source);
        first.SetTarget(1, [float.MaxValue, float.MaxValue, float.MaxValue, float.MaxValue]);
        OrderedBatchRequest request = new([
            OrderedBatchItem.Admit(new OrderedBatchItemId("first"), first.AdmitDispatch()),
            OrderedBatchItem.Admit(new OrderedBatchItemId("later"), later.AdmitDispatch()),
        ]);

        // When: The concrete registered dispatcher runs inside the existing resident envelope.
        OrderedBatchResult result = OrderedBatchOperations.RunOrderedBatch(
            request,
            new OrderedBatchCancellationSource()
        );

        // Then: The failed train publishes no partial state and the later item remains explicitly not run.
        Assert.Equal(OrderedBatchItemDisposition.ExecutedFailure, result.Items[0].Disposition);
        Assert.Equal(3, result.Items[0].SingleRequestResult!.ExitCode);
        Assert.Equal(OrderedBatchItemDisposition.NotRunAfterFailure, result.Items[1].Disposition);
        Assert.Equal("later", result.Items[1].ItemId.Value);
        Assert.False(File.Exists(later.Context.ReportPath));
        TrainOperationFailureTests.RequireNoState(first.Context, authenticated: true);
    }
}

/// <summary>
/// Test-only scheduler boundary around a real admitted item; no numerical or protocol implementation is substituted.
/// </summary>
internal sealed class CancelAfterTrain(IOrderedBatchItem actual, OrderedBatchCancellationSource cancellation)
    : IOrderedBatchItem
{
    public OrderedBatchItemId ItemId => actual.ItemId;

    public OrderedBatchSingleRequestResult Execute()
    {
        OrderedBatchSingleRequestResult result = actual.Execute();
        _ = OrderedBatchOperations.Cancel(new OrderedBatchCancellationRequest(cancellation));
        return result;
    }
}
