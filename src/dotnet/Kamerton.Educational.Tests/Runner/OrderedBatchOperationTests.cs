using System;
using System.IO;
using System.Reflection;
using System.Text;
using Kamerton.Contracts.V1;
using Kamerton.Educational.Runner;
using Kamerton.Educational.Runner.Executions;
using Kamerton.Educational.Tests.Capability;
using Kamerton.RunnerSupport;
using Kamerton.RunnerSupport.Admission;
using Kamerton.TestSupport.ActivationCache;
using Xunit;

namespace Kamerton.Educational.Tests.Runner;

/// <summary>Verifies registry-bound, stop-first, boundary-cancelled resident batches.</summary>
public sealed class OrderedBatchOperationTests
{
    /// <summary>Post-dispatch file capture preserves every closed exit and exact ordinary report presence.</summary>
    [Theory]
    [InlineData(0, true, Label = "success-report")]
    [InlineData(1, true, Label = "failed-report")]
    [InlineData(2, true, Label = "configuration-report")]
    [InlineData(3, true, Label = "non-finite-report")]
    [InlineData(4, true, Label = "io-report")]
    [InlineData(5, true, Label = "capability-report")]
    [InlineData(0, false, Label = "success-exit-without-report")]
    [InlineData(1, false, Label = "failed-exit-without-report")]
    [InlineData(2, false, Label = "configuration-exit-without-report")]
    [InlineData(3, false, Label = "non-finite-exit-without-report")]
    [InlineData(4, false, Label = "io-exit-without-report")]
    [InlineData(5, false, Label = "capability-exit-without-report")]
    public void ShouldPreserveExitAndBytesWhenPublishedOrdinaryReportIsCaptured(int exitCode, bool published)
    {
        // Given: An unused report path and opaque capture-control bytes, without invoking an engine dispatch.
        using BatchDispatchFixture fixture = BatchDispatchFixture.Capabilities();
        byte[] reportBytes = [0, 13, 255];
        if (published)
        {
            File.WriteAllBytes(fixture.ReportPath, reportBytes);
        }
        // When: The post-dispatch adapter captures exactly the supplied exit and actual file state.
        OrderedBatchSingleRequestResult result = OrderedBatchOperations.CapturePublishedReport(
            exitCode,
            fixture.ReportPath
        );
        // Then: Neither missing bytes nor an alternate exit are invented; capture does not validate report JSON.
        Assert.Equal(exitCode, result.ExitCode);
        Assert.Equal(published, result.ReportPublished);
        byte[] expected = published ? reportBytes : [];
        Assert.Equal(expected, result.ReportBytes.ToArray());
    }

    /// <summary>Unknown process exits remain constructor errors rather than becoming IO fallback outcomes.</summary>
    [Theory]
    [InlineData(-1, Label = "below-closed-exits")]
    [InlineData(6, Label = "above-closed-exits")]
    public void ShouldKeepClosedExitFailureWhenReportCaptureReceivesUnknownExit(int exitCode)
    {
        // Given: A nonempty report file and an exit adjacent to the unchanged closed protocol set.
        using BatchDispatchFixture fixture = BatchDispatchFixture.Capabilities();
        File.WriteAllBytes(fixture.ReportPath, [1]);
        // When: File reading succeeds but the existing result constructor rejects the exit.
        OrderedBatchException error = Assert.Throws<OrderedBatchException>(() =>
            OrderedBatchOperations.CapturePublishedReport(exitCode, fixture.ReportPath)
        );
        // Then: Constructor failures are not swallowed by the adapter's IO/unauthorized filter.
        Assert.Equal("Single-request result must preserve its closed exit and exact report presence.", error.Message);
    }

    /// <summary>An existing empty file does not become an absent report or a fabricated successful capture.</summary>
    [Fact]
    public void ShouldKeepPresenceFailureWhenPublishedOrdinaryReportIsEmpty()
    {
        // Given: A report path exists, but its complete byte sequence is empty.
        using BatchDispatchFixture fixture = BatchDispatchFixture.Capabilities();
        File.WriteAllBytes(fixture.ReportPath, []);
        // When: The adapter preserves actual file existence and lets the original constructor check presence.
        OrderedBatchException error = Assert.Throws<OrderedBatchException>(() =>
            OrderedBatchOperations.CapturePublishedReport(ProtocolConstants.SuccessExitCode, fixture.ReportPath)
        );
        // Then: Empty published reports remain contract failures, not IO fallback or invented missing-file rows.
        Assert.Contains("exact report presence", error.Message, StringComparison.Ordinal);
    }

    /// <summary>Proves batch bytes are the exact ordinary registered-dispatch report bytes.</summary>
    [Fact]
    public void ShouldMatchSingleRequestBytesWhenRegisteredBatchItemSucceeds()
    {
        // Given: Equivalent admitted capability requests for single and resident-batch execution.
        using BatchDispatchFixture single = BatchDispatchFixture.Capabilities();
        using BatchDispatchFixture batched = BatchDispatchFixture.Capabilities();
        int singleExit = RegisteredRunnerOperations.Dispatch(single.Request);
        byte[] singleReport = File.ReadAllBytes(single.ReportPath);
        OrderedBatchRequest request = new([
            OrderedBatchItem.Admit(new OrderedBatchItemId("capabilities"), batched.Request),
        ]);

        // When: The batch routes its item through the registered ordinary dispatcher.
        OrderedBatchResult result = OrderedBatchOperations.RunOrderedBatch(
            request,
            new OrderedBatchCancellationSource()
        );

        // Then: Exit and report bytes are byte-identical to the ordinary single path.
        OrderedBatchSingleRequestResult actual = result.Items[0].SingleRequestResult!;
        Assert.Equal(singleExit, actual.ExitCode);
        Assert.True(actual.ReportPublished);
        Assert.Equal(singleReport, actual.ReportBytes.ToArray());
        Assert.Equal(OrderedBatchItemDisposition.ExecutedSuccess, result.Items[0].Disposition);
    }

    /// <summary>Proves an ordinary failure stops and preserves every later registered identity.</summary>
    [Fact]
    public void ShouldMarkLaterItemsNotRunWhenRegisteredOrdinaryRequestFails()
    {
        // Given: A registered unimplemented request followed by a valid capability request.
        using BatchDispatchFixture failing = BatchDispatchFixture.Selftest();
        using BatchDispatchFixture later = BatchDispatchFixture.Capabilities();
        OrderedBatchRequest request = new([
            OrderedBatchItem.Admit(new OrderedBatchItemId("failing"), failing.Request),
            OrderedBatchItem.Admit(new OrderedBatchItemId("later"), later.Request),
        ]);

        // When: The first ordinary request publishes its reached-operation failure.
        OrderedBatchResult result = OrderedBatchOperations.RunOrderedBatch(
            request,
            new OrderedBatchCancellationSource()
        );

        // Then: Its exact report is retained and later admitted work is not dispatched.
        Assert.Equal(OrderedBatchItemDisposition.ExecutedFailure, result.Items[0].Disposition);
        OrderedBatchSingleRequestResult failed = result.Items[0].SingleRequestResult!;
        Assert.Equal(ProtocolConstants.FailedExitCode, failed.ExitCode);
        Assert.Equal(File.ReadAllBytes(failing.ReportPath), failed.ReportBytes.ToArray());
        Assert.Equal(OrderedBatchItemDisposition.NotRunAfterFailure, result.Items[1].Disposition);
        Assert.Equal("later", result.Items[1].ItemId.Value);
        Assert.False(File.Exists(later.ReportPath));
    }

    /// <summary>Proves ordinary I/O totalization still yields rows for all remaining identities.</summary>
    [Fact]
    public void ShouldPreserveRowsWhenConcreteOrdinaryDispatchFailsBeforePublication()
    {
        // Given: Equivalent ordinary and batched dispatches whose output directories disappear.
        using BatchDispatchFixture single = BatchDispatchFixture.Selftest();
        using BatchDispatchFixture failing = BatchDispatchFixture.Selftest();
        using BatchDispatchFixture later = BatchDispatchFixture.Capabilities();
        Directory.Delete(single.OutputDirectory, recursive: true);
        Directory.Delete(failing.OutputDirectory, recursive: true);
        File.WriteAllText(single.OutputDirectory, "blocks-directory-creation");
        File.WriteAllText(failing.OutputDirectory, "blocks-directory-creation");
        int singleExit = RegisteredRunnerOperations.Dispatch(single.Request);
        OrderedBatchRequest request = new([
            OrderedBatchItem.Admit(new OrderedBatchItemId("io-failure"), failing.Request),
            OrderedBatchItem.Admit(new OrderedBatchItemId("later"), later.Request),
        ]);

        // When: The exact admitted ordinary dispatcher totalizes its pre-publication failure.
        OrderedBatchResult result = OrderedBatchOperations.RunOrderedBatch(
            request,
            new OrderedBatchCancellationSource()
        );

        // Then: The batch retains the ordinary outcome and every later identity is represented.
        OrderedBatchSingleRequestResult failed = result.Items[0].SingleRequestResult!;
        Assert.Equal(singleExit, failed.ExitCode);
        Assert.Equal(ProtocolConstants.IoOrFormatErrorExitCode, failed.ExitCode);
        Assert.False(failed.ReportPublished);
        Assert.Empty(failed.ReportBytes.ToArray());
        Assert.False(File.Exists(single.ReportPath));
        Assert.Equal(OrderedBatchItemDisposition.NotRunAfterFailure, result.Items[1].Disposition);
        Assert.False(File.Exists(later.ReportPath));
    }

    /// <summary>Proves cancellation is observed at the next item boundary without dispatch.</summary>
    [Fact]
    public void ShouldCancelAllItemsWhenCancellationExistsAtFirstBoundary()
    {
        // Given: Two admitted ordinary items and an already requested cooperative cancellation.
        using BatchDispatchFixture first = BatchDispatchFixture.Selftest();
        using BatchDispatchFixture second = BatchDispatchFixture.Selftest();
        OrderedBatchCancellationSource cancellation = new();
        OrderedBatchCancellationReceipt receipt = OrderedBatchOperations.Cancel(
            new OrderedBatchCancellationRequest(cancellation)
        );
        OrderedBatchRequest request = new([
            OrderedBatchItem.Admit(new OrderedBatchItemId("first"), first.Request),
            OrderedBatchItem.Admit(new OrderedBatchItemId("second"), second.Request),
        ]);

        // When: The loop reaches its first between-item cancellation boundary.
        OrderedBatchResult result = OrderedBatchOperations.RunOrderedBatch(request, cancellation);

        // Then: No protocol exit is invented and both stable identities are explicitly cancelled.
        Assert.False(receipt.WasAlreadyRequested);
        Assert.True(receipt.IsCancellationRequested);
        Assert.All(result.Items, item =>
        {
            Assert.Equal(OrderedBatchItemDisposition.CancelledBeforeExecution, item.Disposition);
            Assert.Null(item.SingleRequestResult);
        });
        Assert.False(File.Exists(first.ReportPath));
        Assert.False(File.Exists(second.ReportPath));
    }

    /// <summary>Proves callbacks, empty batches, and unknown exits cannot enter the contract.</summary>
    [Fact]
    public void ShouldRefuseArbitraryWorkAndVacuousOrUnknownOutcomesWhenValuesAreAdmitted()
    {
        // Given: The closed batch-item type and values outside finite process taxonomy.
        ConstructorInfo constructor = Assert.Single(
            typeof(OrderedBatchItem).GetConstructors(BindingFlags.Instance | BindingFlags.NonPublic)
        );

        // When: Its sole construction boundary and invalid batch/result values are inspected.
        ParameterInfo[] parameters = constructor.GetParameters();
        OrderedBatchException empty = Assert.Throws<OrderedBatchException>(() => new OrderedBatchRequest([]));
        OrderedBatchException exit = Assert.Throws<OrderedBatchException>(() =>
            new OrderedBatchSingleRequestResult(6, reportPublished: true, [1])
        );

        // Then: Only RunnerDispatchRequest can enter; arbitrary delegates and vacuous success cannot.
        Assert.Equal(typeof(RunnerDispatchRequest), parameters[1].ParameterType);
        Assert.DoesNotContain(parameters, parameter => typeof(Delegate).IsAssignableFrom(parameter.ParameterType));
        Assert.Contains("nonempty", empty.Message, StringComparison.Ordinal);
        Assert.Contains("closed exit", exit.Message, StringComparison.Ordinal);
    }
}

internal sealed class BatchDispatchFixture : IBatchDispatchFixture
{
    private BatchDispatchFixture(string requestJson, string verb)
    {
        DirectoryPath = RunnerTestContext.CreateTestDirectory();
        ReportPath = RunnerTestContext.PrepareOutput(DirectoryPath);
        string requestPath = Path.Combine(DirectoryPath, "request.json");
        byte[] bytes = Encoding.UTF8.GetBytes(requestJson);
        File.WriteAllBytes(requestPath, bytes);
        EngineRequest request = ProtocolJson.DeserializeRequest(bytes);
        RunnerInvocation invocation = new(verb, requestPath, ReportPath);
        Request = new RunnerDispatchRequest(
            invocation,
            request,
            ProtocolJson.CanonicalSha256(bytes),
            ArtifactPath.ResolveOutputPlan(requestPath, ReportPath, request),
            ExecutionConfigurationMapper.FromProtocol(request.RequestedExecution)
        );
    }

    internal string DirectoryPath { get; }

    internal string OutputDirectory => Request.PublicationPlan.OutputDirectory;

    public string ReportPath { get; }

    internal RunnerDispatchRequest Request { get; }

    EngineRequest IBatchDispatchFixture.OriginalRequest => Request.Request;

    internal static BatchDispatchFixture Capabilities()
    {
        return new BatchDispatchFixture(CapabilityQueryTestContext.RequestJson, "capabilities");
    }

    internal static BatchDispatchFixture Selftest()
    {
        return new BatchDispatchFixture(RunnerTestContext.RequestJson, "selftest");
    }

    EngineRequest IBatchDispatchFixture.Admit(string verb, EngineRequest request)
    {
        RunnerInvocation invocation = new(verb, Request.Invocation.RequestPath, ReportPath);
        return new RunnerDispatchRequest(
            invocation,
            request,
            Request.RequestSha256,
            Request.PublicationPlan,
            Request.Execution
        ).Request;
    }

    public void Dispose()
    {
        if (Directory.Exists(DirectoryPath))
        {
            Directory.Delete(DirectoryPath, recursive: true);
        }
        else if (File.Exists(DirectoryPath))
        {
            File.Delete(DirectoryPath);
        }
    }
}
