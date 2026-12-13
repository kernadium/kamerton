using System;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Text;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Engine.Capability;
using Kamerton.Optimized.Kernels;
using Kamerton.Optimized.Kernels.Kernel;
using Kamerton.Optimized.Runner;
using Kamerton.Optimized.Runner.Artifact;
using Kamerton.Optimized.Runner.Executions;
using Kamerton.Optimized.Runner.Training;
using Kamerton.RunnerSupport;
using Kamerton.RunnerSupport.Admission;
using Kamerton.TestSupport.ActivationCache;
using Kamerton.TestSupport.Runner;
using Xunit;

namespace Kamerton.Optimized.Tests;

/// <summary>Exercises dotnet_optimized's five runner operations over neutral runner-support mechanics.</summary>
public sealed class OptimizedRunnerOperationTests
{
    /// <summary>Proves dotnet_optimized owns exactly the five approved strongly typed runner adapters.</summary>
    [Fact]
    public void ShouldExposeExactlyFiveRunnerOperationAdaptersWhenMethodsAreInspected()
    {
        // Given: dotnet_optimized's engine-owned runner adapter rather than an dotnet_educational registry dependency.
        string[] expected = ["Cancel", "Dispatch", "ParseRequest", "PublishArtifacts", "RunOrderedBatch"];

        // When: Its deliberately declared operation methods are projected.
        string[] actual =
        [
            .. typeof(OptimizedRegisteredRunnerOperations)
                .GetMethods(BindingFlags.NonPublic | BindingFlags.Static | BindingFlags.DeclaredOnly)
                .Select(method => method.Name)
                .Order(StringComparer.Ordinal),
        ];

        // Then: No runner operation is omitted, inferred, or imported from dotnet_educational.
        Assert.Equal(expected, actual);
    }

    /// <summary>Proves parse_request uses the shared parser while returning the exact wire DTO.</summary>
    [Fact]
    public void ShouldParseRequestWhenDotnetOptimizedAdapterReceivesOwnedBytes()
    {
        // Given: One canonical dotnet_optimized selftest request.
        byte[] bytes = Encoding.UTF8.GetBytes(OptimizedRunnerTestContext.RequestJson);
        RunnerParseRequestInput input = new(bytes);
        Array.Clear(bytes);

        // When: dotnet_optimized invokes its parse_request adapter.
        EngineRequest request = OptimizedRegisteredRunnerOperations.ParseRequest(input);

        // Then: The dotnet_optimized execution and ordinary verb identities are preserved.
        Assert.Equal("selftest", request.Verb);
        Assert.Equal("dotnet_optimized", request.RequestedExecution.EngineId);
        Assert.Equal("request-1", request.RequestId);
    }

    /// <summary>Proves the real dotnet_optimized host composes parse, dispatch, and create-once publication.</summary>
    [Fact]
    public void ShouldPublishDotnetOptimizedRouteFailureWhenRealHostDispatchesPreAdmissionRequest()
    {
        // Given: A valid request reaching dotnet_optimized's real executable-host boundary.
        string directory = OptimizedRunnerTestContext.CreateDirectory();
        try
        {
            string requestPath = Path.Combine(directory, "request.json");
            string reportPath = OptimizedRunnerTestContext.PrepareReport(directory);
            byte[] requestBytes = Encoding.UTF8.GetBytes(OptimizedRunnerTestContext.RequestJson);
            File.WriteAllBytes(requestPath, requestBytes);

            // When: The engine-owned host admits and dispatches the request.
            int exitCode = OptimizedRunnerHost.Run(["selftest", "--request", requestPath, "--report", reportPath]);

            // Then: dotnet_optimized publishes honest reached-route evidence without claiming admission.
            Assert.Equal(ProtocolConstants.FailedExitCode, exitCode);
            using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(reportPath));
            JsonElement root = report.RootElement;
            CapabilityReportAssertions.RequireCurrentProvenance(root);
            Assert.Equal(ProtocolConstants.FailedStatus, root.GetProperty("status").GetString());
            Assert.Equal(JsonValueKind.Null, root.GetProperty("refusal").ValueKind);
            Assert.Equal(JsonValueKind.Null, root.GetProperty("capabilities").ValueKind);
            Assert.Equal(
                "dotnet_optimized",
                root.GetProperty("resolved_execution").GetProperty("engine_id").GetString()
            );
            Assert.Equal(
                "dotnet_optimized.selftest",
                root.GetProperty("error").GetProperty("reached_route").GetString()
            );
            Assert.Equal(
                ProtocolConstants.OperationNotImplementedReasonCode,
                root.GetProperty("error").GetProperty("reason_code").GetString()
            );
            Assert.Equal(ProtocolJson.CanonicalSha256(requestBytes), root.GetProperty("request_sha256").GetString());
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    /// <summary>Proves run_ordered_batch retains exact dotnet_optimized report bytes and stops first.</summary>
    [Fact]
    public void ShouldStopOrderedBatchWhenExactDotnetOptimizedDispatchFails()
    {
        // Given: Equivalent direct and batched requests plus one later admitted dotnet_optimized item.
        using OptimizedBatchFixture single = new();
        using OptimizedBatchFixture first = new();
        using OptimizedBatchFixture later = new();
        int singleExit = OptimizedRegisteredRunnerOperations.Dispatch(single.Request);
        byte[] singleReport = File.ReadAllBytes(single.ReportPath);
        OrderedBatchRequest batch = new([
            OptimizedOrderedBatchItem.Admit(new OrderedBatchItemId("first"), first.Request),
            OptimizedOrderedBatchItem.Admit(new OrderedBatchItemId("later"), later.Request),
        ]);

        // When: dotnet_optimized invokes its shared stop-first ordered state machine.
        OrderedBatchResult result = OptimizedRegisteredRunnerOperations.RunOrderedBatch(
            new RunOrderedBatchRequest(batch, new OrderedBatchCancellationSource())
        );

        // Then: Single-request bytes are identical and the second engine dispatch is not run.
        OrderedBatchSingleRequestResult executed = result.Items[0].SingleRequestResult!;
        Assert.Equal(OrderedBatchItemDisposition.ExecutedFailure, result.Items[0].Disposition);
        Assert.Equal(singleExit, executed.ExitCode);
        Assert.Equal(singleReport, executed.ReportBytes.ToArray());
        Assert.Equal(singleReport, File.ReadAllBytes(first.ReportPath));
        Assert.Equal(OrderedBatchItemDisposition.NotRunAfterFailure, result.Items[1].Disposition);
        Assert.False(File.Exists(later.ReportPath));
    }

    /// <summary>Proves cancel is cooperative and observed before the first dotnet_optimized item boundary.</summary>
    [Fact]
    public void ShouldCancelDotnetOptimizedBatchBeforeDispatchWhenCancellationWasRequested()
    {
        // Given: One admitted dotnet_optimized item and its independent cooperative cancellation source.
        using OptimizedBatchFixture item = new();
        OrderedBatchCancellationSource cancellation = new();
        OrderedBatchCancellationReceipt receipt = OptimizedRegisteredRunnerOperations.Cancel(
            new OrderedBatchCancellationRequest(cancellation)
        );
        OrderedBatchRequest batch = new([
            OptimizedOrderedBatchItem.Admit(new OrderedBatchItemId("cancelled"), item.Request),
        ]);

        // When: run_ordered_batch observes the next item boundary.
        OrderedBatchResult result = OptimizedRegisteredRunnerOperations.RunOrderedBatch(
            new RunOrderedBatchRequest(batch, cancellation)
        );

        // Then: Cancellation is explicit and no report-producing dispatch occurred.
        Assert.False(receipt.WasAlreadyRequested);
        Assert.True(receipt.IsCancellationRequested);
        Assert.Equal(OrderedBatchItemDisposition.CancelledBeforeExecution, result.Items[0].Disposition);
        Assert.Null(result.Items[0].SingleRequestResult);
        Assert.False(File.Exists(item.ReportPath));
    }

    /// <summary>Proves publish_artifacts binds shared publication to dotnet_optimized outcome verification.</summary>
    [Fact]
    public void ShouldPublishValidatedFailureWhenDotnetOptimizedPublishAdapterIsInvoked()
    {
        // Given: An dotnet_optimized-owned failure report and a fresh shared publication plan.
        using OptimizedBatchFixture fixture = new();
        EngineReport report = fixture.CreateNotImplementedReport();

        // When: dotnet_optimized invokes publish_artifacts directly.
        RunnerOperationCompletion completion = OptimizedRegisteredRunnerOperations.PublishArtifacts(
            new RunnerPublishArtifactsRequest(fixture.Request.PublicationPlan, report)
        );

        // Then: The create-once report is present and the operation completed normally.
        Assert.Equal(RunnerOperationCompletion.Completed, completion);
        Assert.Equal(ProtocolJson.SerializeReport(report), File.ReadAllBytes(fixture.ReportPath));
    }

    /// <summary>Proves capability success requires a complete evidence-bound result.</summary>
    [Fact]
    public void ShouldRejectCapabilityReportWhenEvidenceResultIsAbsent()
    {
        // Given: A forged successful capabilities outcome without an evidence-bound result.
        using OptimizedBatchFixture fixture = new();
        JsonElement provenance = OptimizedTrainingReport.Provenance();
        EngineReport report = new(
            ProtocolConstants.ContractId,
            fixture.Request.Request.RequestId,
            fixture.Request.RequestSha256,
            "capabilities",
            ProtocolConstants.SuccessStatus,
            ProtocolConstants.SuccessExitCode,
            fixture.Request.Request.RequestedExecution,
            fixture.Request.Execution,
            [],
            [],
            null,
            null,
            null,
            provenance
        );

        // When: The report reaches dotnet_optimized's engine-owned publication verifier.
        void Act()
        {
            OptimizedRegisteredRunnerOperations.PublishArtifacts(
                new RunnerPublishArtifactsRequest(fixture.Request.PublicationPlan, report)
            );
        }

        // Then: No shared mechanic can turn the incomplete claim into committed evidence.
        Assert.Throws<ArtifactWriteException>(Act);
        Assert.False(File.Exists(fixture.ReportPath));
    }

    /// <summary>Proves the implemented capability route cannot claim it is unimplemented.</summary>
    [Fact]
    public void ShouldRejectOperationFailureWhenCapabilityRouteIsImplemented()
    {
        // Given: A failed capability report carrying the unimplemented-operation reason
        using OptimizedBatchFixture fixture = new();
        JsonElement provenance = OptimizedTrainingReport.Provenance();
        EngineReport report = new(
            ProtocolConstants.ContractId,
            fixture.Request.Request.RequestId,
            fixture.Request.RequestSha256,
            "capabilities",
            ProtocolConstants.FailedStatus,
            ProtocolConstants.FailedExitCode,
            fixture.Request.Request.RequestedExecution,
            fixture.Request.Execution,
            [],
            [],
            null,
            new ProtocolError(
                ProtocolConstants.OperationNotImplementedReasonCode,
                "The capability operation is implemented.",
                "dotnet_optimized.capabilities"
            ),
            null,
            provenance
        );

        // When: The report reaches dotnet_optimized's outcome verifier
        void Classify()
        {
            _ = OptimizedArtifactReportOutcome.IsSuccess(report);
        }

        // Then: The operation-not-implemented classification is rejected
        Assert.Throws<ArtifactWriteException>(Classify);
    }

    /// <summary>Proves a capability query reports false facts instead of refusing.</summary>
    [Fact]
    public void ShouldRejectCapabilityRefusalWhenQueryCanReportFalseFacts()
    {
        // Given: A forged capability refusal for one queryable false provider fact
        using OptimizedBatchFixture fixture = new();
        CapabilityPredicateRegistration predicate =
            CapabilityRegistry.DotNetOptimizedSoftwareManagedSharedMemoryRoutePresent;
        CapabilityRefusal refusal = new(
            predicate.UnsupportedReasonCode,
            "The query tried to refuse a false fact.",
            predicate.PredicateId,
            predicateValue: false
        );
        JsonElement provenance = OptimizedTrainingReport.Provenance();
        EngineReport report = new(
            ProtocolConstants.ContractId,
            fixture.Request.Request.RequestId,
            fixture.Request.RequestSha256,
            "capabilities",
            ProtocolConstants.CapabilityRefusedStatus,
            ProtocolConstants.CapabilityRefusedExitCode,
            fixture.Request.Request.RequestedExecution,
            fixture.Request.Execution,
            [],
            [],
            refusal,
            null,
            null,
            provenance
        );

        // When: The refusal reaches dotnet_optimized's outcome verifier
        void Classify()
        {
            _ = OptimizedArtifactReportOutcome.IsSuccess(report);
        }

        // Then: The query cannot manufacture exit five instead of publishing false rows
        Assert.Throws<ArtifactWriteException>(Classify);
    }
}

/// <summary>Verifies the Option-A package and engine/executable dependency directions.</summary>
public sealed class OptimizedRunnerBoundaryTests
{
    /// <summary>
    /// Proves dotnet_optimized and neutral support have no dotnet_optimized-to-dotnet_educational assembly reference.
    /// </summary>
    [Fact]
    public void ShouldKeepSharedSupportFreeOfEducationalReferencesWhenBoundariesAreInspected()
    {
        // Given: The neutral support, exact native API plus dotnet_optimized host, and zero-API executable assemblies.
        Assembly support = typeof(RunnerRequestMechanics).Assembly;
        Assembly optimized = typeof(OptimizedRunnerHost).Assembly;
        Assembly executable = Assembly.Load("Kamerton.Optimized.Runner");
        Type[] expectedExports =
        [
            typeof(OptimizedRunnerHost),
            typeof(OptimizedExecution),
            typeof(OptimizedExecution<>),
            typeof(OptimizedExecutionForwardResult<>),
            typeof(OptimizedExecutionBackwardResult<>),
            typeof(OptimizedExecutionStepResult<>),
            typeof(OptimizedExecutionSnapshot),
            typeof(OptimizedExecutionCheckpoint),
            typeof(OptimizedPreparedPrediction<>),
            typeof(OptimizedCapabilitySnapshot),
            typeof(OptimizedDTypeCapability),
            typeof(ExecutionConfigurations),
            typeof(FloatTensor<>),
            typeof(OwnedTensorStorage<>),
            typeof(TensorViewBinding),
            typeof(KernelException),
        ];

        // When: Direct assembly references and public seams are inspected.
        string[] supportReferences = ReferencedAssemblyNames(support);
        string[] optimizedReferences = ReferencedAssemblyNames(optimized);
        string[] executableReferences = ReferencedAssemblyNames(executable);

        // Then: Support stays backend-free; dotnet_optimized consumes it and never consumes dotnet_educational.
        Assert.Contains("Kamerton.Contracts", supportReferences, StringComparer.Ordinal);
        Assert.DoesNotContain("Kamerton.Educational", supportReferences, StringComparer.Ordinal);
        Assert.DoesNotContain("Kamerton.Optimized", supportReferences, StringComparer.Ordinal);
        Assert.Empty(support.GetExportedTypes());
        Assert.Contains("Kamerton.RunnerSupport", optimizedReferences, StringComparer.Ordinal);
        Assert.DoesNotContain("Kamerton.Educational", optimizedReferences, StringComparer.Ordinal);
        Assert.Equal(
            expectedExports.OrderBy(type => type.FullName, StringComparer.Ordinal),
            optimized.GetExportedTypes().OrderBy(type => type.FullName, StringComparer.Ordinal)
        );
        Assert.Contains("Kamerton.Optimized", executableReferences, StringComparer.Ordinal);
        Assert.DoesNotContain("Kamerton.Contracts", executableReferences, StringComparer.Ordinal);
        Assert.Empty(executable.GetExportedTypes());
    }

    private static string[] ReferencedAssemblyNames(Assembly assembly)
    {
        return
        [
            .. assembly
                .GetReferencedAssemblies()
                .Select(reference => reference.Name ?? string.Empty)
                .Order(StringComparer.Ordinal),
        ];
    }
}

internal sealed class OptimizedBatchFixture : IBatchDispatchFixture
{
    internal OptimizedBatchFixture()
    {
        DirectoryPath = OptimizedRunnerTestContext.CreateDirectory();
        ReportPath = OptimizedRunnerTestContext.PrepareReport(DirectoryPath);
        string requestPath = Path.Combine(DirectoryPath, "request.json");
        byte[] requestBytes = Encoding.UTF8.GetBytes(OptimizedRunnerTestContext.RequestJson);
        File.WriteAllBytes(requestPath, requestBytes);
        EngineRequest request = ProtocolJson.DeserializeRequest(requestBytes);
        Request = new OptimizedRunnerDispatchRequest(
            new RunnerInvocation("selftest", requestPath, ReportPath),
            request,
            ProtocolJson.CanonicalSha256(requestBytes),
            ArtifactPath.ResolveOutputPlan(requestPath, ReportPath, request),
            OptimizedExecutionConfigurationMapper.FromProtocol(request.RequestedExecution)
        );
    }

    internal string DirectoryPath { get; }

    public string ReportPath { get; }

    internal OptimizedRunnerDispatchRequest Request { get; }

    EngineRequest IBatchDispatchFixture.OriginalRequest => Request.Request;

    internal EngineReport CreateNotImplementedReport()
    {
        JsonElement provenance = OptimizedTrainingReport.Provenance();
        return new EngineReport(
            ProtocolConstants.ContractId,
            Request.Request.RequestId,
            Request.RequestSha256,
            Request.Request.Verb,
            ProtocolConstants.FailedStatus,
            ProtocolConstants.FailedExitCode,
            Request.Request.RequestedExecution,
            Request.Execution,
            [],
            [],
            null,
            new ProtocolError(
                ProtocolConstants.OperationNotImplementedReasonCode,
                "The optimized engine has not admitted this protocol operation yet.",
                "dotnet_optimized.selftest"
            ),
            null,
            provenance
        );
    }

    EngineRequest IBatchDispatchFixture.Admit(string verb, EngineRequest request)
    {
        RunnerInvocation invocation = new(verb, Request.Invocation.RequestPath, ReportPath);
        return new OptimizedRunnerDispatchRequest(
            invocation,
            request,
            Request.RequestSha256,
            Request.PublicationPlan,
            Request.Execution
        ).Request;
    }

    public void Dispose()
    {
        Directory.Delete(DirectoryPath, recursive: true);
    }
}

internal static class OptimizedRunnerTestContext
{
    internal const string CapabilitiesRequestJson = """
        {"contract_id":"kamerton:engine_protocol:1.0","request_id":"capability-request-1","verb":"capabilities","output_directory":"outputs","requested_execution":{"engine_id":"dotnet_optimized","backend_id":"cpu_simd","provider_id":"project_owned_simd","configuration_id":"dotnet_optimized_cpu_simd_fp32","target_id":"cpu","device_id":"host_cpu","master_dtype":"fp32","compute_dtype":"fp32","accumulation_dtype":"fp32","storage_dtype":"fp32","materialization_permission":"forbid"},"allow_substitution":false,"configuration":{},"inputs":[],"expected_outputs":[{"name":"capability_evidence","contract_id":"kamerton:engine_protocol:1.0","media_type":"application/json","path":"outputs/capability.json"}]}
        """;

    internal const string RequestJson = """
        {"contract_id":"kamerton:engine_protocol:1.0","request_id":"request-1","verb":"selftest","output_directory":"outputs","requested_execution":{"engine_id":"dotnet_optimized","backend_id":"cpu_simd","provider_id":"project_owned_simd","configuration_id":"dotnet_optimized_cpu_simd_fp32","target_id":"cpu","device_id":"host_cpu","master_dtype":"fp32","compute_dtype":"fp32","accumulation_dtype":"fp32","storage_dtype":"fp32","materialization_permission":"forbid"},"allow_substitution":false,"configuration":{},"inputs":[],"expected_outputs":[]}
        """;

    internal static string CreateDirectory()
    {
        return TestDirectories.Create("kamerton-optimized-runner");
    }

    internal static string PrepareReport(string directory)
    {
        string outputDirectory = Path.Combine(directory, "outputs");
        Directory.CreateDirectory(outputDirectory);
        return Path.Combine(outputDirectory, "report.json");
    }
}
