using System.IO;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.Optimized.Runner;
using Kamerton.Optimized.Runner.Forward;
using Kamerton.Optimized.Tests.Capability;
using Kamerton.RunnerSupport;
using Kamerton.RunnerSupport.Admission;
using Xunit;

namespace Kamerton.Optimized.Tests.Forward;

/// <summary>Actual optimized forward error publication, without an unsafe physical allocation.</summary>
public sealed class OptimizedForwardAllocationFailureTests
{
    /// <summary>The existing producer reader can fail allocation only as a failed, output-free transaction.</summary>
    [Fact]
    public void ShouldPreserveAllocationTaxonomyWhenSnapshotProducerConstructionFails()
    {
        // Given: Real optimized parameters/inputs and an admitted cache-bearing request.
        using OptimizedForwardProcessContext context = new(loss: null);
        context.DeclareOutput("activation_cache");
        byte[] bytes = ProtocolJson.Canonicalize(JsonSerializer.SerializeToUtf8Bytes(context.Request));
        string path = Path.Combine(context.DirectoryPath, "request.json");
        File.WriteAllBytes(path, bytes);
        EngineRequest request = ProtocolJson.DeserializeRequest(bytes);
        OptimizedRunnerDispatchRequest dispatch = new(
            new RunnerInvocation("forward", path, context.ReportPath),
            request,
            ProtocolJson.CanonicalSha256(bytes),
            ArtifactPath.ResolveOutputPlan(path, context.ReportPath, request),
            context.Execution
        );
        // When: The real execution adapter's existing producer boundary throws, rather than allocating huge data.
        int code = OptimizedForwardOperation.Execute(dispatch, static _ =>
            throw new OptimizedResidentProbeFailureTests.InjectedAllocationException()
        );
        // Then: The ordinary error taxonomy and create-once output contract are preserved.
        Assert.Equal(1, code);
        OptimizedForwardVariantTests.RequireReport(context, "failed", 1, "allocation_failed", null);
        OptimizedForwardFailureTests.RequireNoOutputs(context);
    }
}
