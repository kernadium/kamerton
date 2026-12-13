using System;
using System.IO;
using System.Text;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.Optimized.Kernels.Kernel;
using Kamerton.Optimized.Runner;
using Kamerton.Optimized.Runner.Capability;
using Kamerton.Optimized.Runner.Executions;
using Kamerton.RunnerSupport;
using Kamerton.RunnerSupport.Admission;
using Kamerton.SnapshotArtifacts.Selftest;
using Xunit;

namespace Kamerton.Optimized.Tests.Capability;

/// <summary>Unexpected resident-probe failures cannot masquerade as unsupported inference.</summary>
public sealed class OptimizedResidentProbeFailureTests
{
    /// <summary>The actual publication owner retains the failing probe's typed outcome and cause.</summary>
    [Theory]
    [InlineData("invalid", 1, "resident_forward_probe_failed", Label = "invalid-internal-probe")]
    [InlineData("nonfinite", 3, "non_finite", Label = "nonfinite-probe")]
    [InlineData("io", 1, "resident_forward_probe_failed", Label = "probe-io-failure")]
    [InlineData("unexpected", 1, "resident_forward_probe_failed", Label = "unexpected-probe-failure")]
    [InlineData("oom", 1, "allocation_failed", Label = "probe-allocation-failure")]
    [InlineData("simd", 0, "not_started", Label = "known-simd-unavailable")]
    public void ShouldPublishFailureWhenResidentProbeCannotComplete(string fault, int expectedCode, string reason)
    {
        // Given: A bounded valid capability request and its real embedded route roster.
        string directory = OptimizedRunnerTestContext.CreateDirectory();
        try
        {
            byte[] bytes = Encoding.UTF8.GetBytes(OptimizedRunnerTestContext.CapabilitiesRequestJson);
            EngineRequest request = ProtocolJson.DeserializeRequest(bytes);
            string path = Path.Combine(directory, "request.json");
            File.WriteAllBytes(path, bytes);
            string reportPath = OptimizedRunnerTestContext.PrepareReport(directory);
            OptimizedRunnerDispatchRequest dispatch = new(
                new RunnerInvocation("capabilities", path, reportPath),
                request,
                ProtocolJson.CanonicalSha256(bytes),
                ArtifactPath.ResolveOutputPlan(path, reportPath, request),
                OptimizedExecutionConfigurationMapper.FromProtocol(request.RequestedExecution)
            );
            DeclaredSelftestRoster roster = DeclaredSelftestRoster.ReadEmbedded(
                typeof(OptimizedCapabilityQueryOperation).Assembly,
                OptimizedCapabilityQueryOperation.SelftestRoutes
            );
            // When: The same owner gets a real typed probe error, not an unavailable-route observation.
            Exception failure = fault switch
            {
                "nonfinite" => new KernelException(KernelException.NonFinite, "TEST_ONLY:probe failed"),
                "simd" => new KernelException(KernelException.SimdUnavailable, "TEST_ONLY:probe failed"),
                "io" => new IOException("TEST_ONLY:probe failed"),
                "oom" => new InjectedAllocationException(),
                "unexpected" => new InjectedProbeException(),
                _ => new InvalidOperationException("TEST_ONLY:probe failed"),
            };
            int code = OptimizedCapabilityQueryOperation.ExecutePrepared(dispatch, roster, route =>
                OptimizedResidentForwardObservation.Observe(route, _ => throw failure)
            );
            // Then: No affirmative/nonaffirmative capability rows or evidence are manufactured.
            Assert.Equal(expectedCode, code);
            using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(reportPath));
            if (fault == "simd")
            {
                foreach (
                    JsonElement row in report
                        .RootElement.GetProperty("capabilities")
                        .GetProperty("resident_forward_sequence")
                        .EnumerateArray()
                )
                {
                    Assert.Equal(reason, row.GetProperty("status").GetString());
                }
                Assert.Equal(JsonValueKind.Null, report.RootElement.GetProperty("error").ValueKind);
                return;
            }
            Assert.Equal(reason, report.RootElement.GetProperty("error").GetProperty("reason_code").GetString());
            Assert.Contains(
                "TEST_ONLY:probe failed",
                report.RootElement.GetProperty("error").GetProperty("message").GetString(),
                StringComparison.Ordinal
            );
            Assert.Equal(JsonValueKind.Null, report.RootElement.GetProperty("capabilities").ValueKind);
            Assert.Empty(report.RootElement.GetProperty("outputs").EnumerateArray());
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    internal sealed class InjectedAllocationException : OutOfMemoryException
    {
        internal InjectedAllocationException()
            : base("TEST_ONLY:probe failed") { }
    }

    private sealed class InjectedProbeException : Exception
    {
        internal InjectedProbeException()
            : base("TEST_ONLY:probe failed") { }
    }
}
