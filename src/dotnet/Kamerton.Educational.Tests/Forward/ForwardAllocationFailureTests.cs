using System;
using System.IO;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.Educational.Runner.Executions;
using Kamerton.Educational.Runner.Forward;
using Kamerton.RunnerSupport;
using Kamerton.RunnerSupport.Admission;
using Xunit;

namespace Kamerton.Educational.Tests.Forward;

/// <summary>Allocation failure at an existing ordinary source boundary remains a typed failed report.</summary>
public sealed class ForwardAllocationFailureTests
{
    /// <summary>A real admitted forward publishes no artifacts when source preparation runs out of memory.</summary>
    [Fact]
    public void ShouldReportAllocationFailureWhenCacheProducerPreparationCannotAllocate()
    {
        // Given: A complete ordinary request whose existing producer-reader seam fails after admission.
        using ForwardOperationTestContext context = new();
        context.DeclareOutput("activation_cache");
        context.SaveRequest();
        string path = Path.Combine(context.DirectoryPath, "request.json");
        byte[] bytes = File.ReadAllBytes(path);
        EngineRequest request = ProtocolJson.DeserializeRequest(bytes);
        ArtifactPublicationPlan plan = ArtifactPath.ResolveOutputPlan(path, context.ReportPath, request);
        // When: The actual forward error boundary receives an injected allocation error, not a real huge allocation.
        int code = ForwardOperation.Execute(
            new RunnerInvocation("forward", path, context.ReportPath),
            request,
            ProtocolJson.CanonicalSha256(bytes),
            plan,
            ExecutionConfigurationMapper.FromProtocol(EducationalExecution.Float32Route),
            static _ => throw new InjectedAllocationFailure()
        );
        // Then: No successful output or cache is advertised and the failure class is retained.
        using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(context.ReportPath));
        Assert.Equal(1, code);
        Assert.Equal(
            "allocation_failed",
            report.RootElement.GetProperty("error").GetProperty("reason_code").GetString()
        );
        Assert.Empty(report.RootElement.GetProperty("outputs").EnumerateArray());
        Assert.False(File.Exists(context.OutputPath("output")));
    }

    private sealed class InjectedAllocationFailure() : OutOfMemoryException("TEST_ONLY:producer allocation");
}
