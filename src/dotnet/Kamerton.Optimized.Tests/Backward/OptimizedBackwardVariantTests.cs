using System.Collections.Generic;
using System.IO;
using System.Text.Json;
using System.Threading.Tasks;
using Kamerton.Contracts.V1;
using Kamerton.Optimized.Runner.Forward;
using Kamerton.Optimized.Tests.Forward;
using Kamerton.Optimized.Tests.TrainStep;
using Kamerton.SnapshotArtifacts;
using Xunit;

namespace Kamerton.Optimized.Tests.Backward;

/// <summary>
/// Recognized deferred roles remain failed operations, malformed associations remain usage, and actual SIMD capability
/// is observed.
/// </summary>
public sealed class OptimizedBackwardVariantTests
{
    /// <summary>Valid optional roles are classified without activating their codec/readers.</summary>
    [Theory]
    [InlineData("report", 4, Label = "malformed-producer-report")]
    [InlineData("reset", 4, Label = "malformed-associated-reset")]
    [InlineData("diagnostics", 1, Label = "held-diagnostic-pair")]
    [InlineData("orphan-reset", 2, Label = "reset-without-report")]
    [InlineData("orphan-selection", 2, Label = "selection-without-output")]
    [InlineData("orphan-output", 2, Label = "output-without-selection")]
    [InlineData("malformed-report", 2, Label = "report-with-tensorpack-contract")]
    public async Task ShouldReportClosedFailureWhenOptionalRolesAreDeferredOrMalformed(string variant, int expectedExit)
    {
        // Given: A held diagnostic envelope or malformed report/reset content and role association.
        using OptimizedBackwardProcessContext context = new();
        if (variant is "report" or "reset" or "malformed-report")
        {
            context.WriteJson("parameter_state_report", "{}"u8.ToArray());
        }
        if (variant is "reset" or "orphan-reset")
        {
            context.WriteJson("last_reset_event", "{}"u8.ToArray());
        }
        if (variant is "diagnostics" or "orphan-selection")
        {
            context.WriteJson("diagnostic_capture_selection", "{}"u8.ToArray());
        }
        if (variant is "diagnostics" or "orphan-output")
        {
            context.Process.DeclareOutput("diagnostic_capture");
        }
        if (variant == "malformed-report")
        {
            context.Input("parameter_state_report")["contract_id"] = OptimizedForwardRequest.TensorPackContract;
        }

        // When: The actual apphost admits the closed role associations before any optional implementation is selected.
        Assert.Equal(expectedExit, await context.Run());

        // Then: Valid unimplemented operations require reached-route failure, never usage/capability refusal or output.
        OptimizedBackwardFailureTests.RequireFailureReport(context, expectedExit);
        OptimizedForwardFailureTests.RequireNoOutputs(context.Process);
        using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(context.Process.ReportPath));
        JsonElement error = report.RootElement.GetProperty("error");
        Assert.Equal(
            expectedExit == 1 ? "operation_not_implemented"
                : expectedExit == 4 ? "invalid_backward_artifact"
                : "invalid_request_or_configuration",
            error.GetProperty("reason_code").GetString()
        );
        if (expectedExit == 1)
        {
            Assert.Equal("dotnet_optimized.backward", error.GetProperty("reached_route").GetString());
        }
        Assert.Equal(JsonValueKind.Null, report.RootElement.GetProperty("refusal").ValueKind);
    }

    /// <summary>Mandatory gradient evidence cannot be fabricated when source/build context is absent.</summary>
    [Fact]
    public async Task ShouldPublishFailureWhenSnapshotSourceContextIsMissing()
    {
        // Given: A valid three-input request with both child-local source facts absent.
        using OptimizedBackwardProcessContext context = new();
        Dictionary<string, string?> environment = OptimizedTrainStepProcessContext.SourceEnvironment;
        environment[SnapshotSourceContext.CommitEnvironmentVariable] = null;
        environment[SnapshotSourceContext.TreeEnvironmentVariable] = null;

        // When: The actual producer tries to bind its mandatory gradient snapshot.
        Assert.Equal(1, await context.Run(environment));

        // Then: Honest implementation failure has no output or invented source identities.
        OptimizedBackwardFailureTests.RequireFailureReport(context, 1);
        OptimizedForwardFailureTests.RequireNoOutputs(context.Process);
        using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(context.Process.ReportPath));
        Assert.Equal(
            "backward_failed_after_admission",
            report.RootElement.GetProperty("error").GetProperty("reason_code").GetString()
        );
    }

    /// <summary>The real runtime capability guard cannot fall back to a different numerical implementation.</summary>
    [Fact]
    public async Task ShouldReportCapabilityRefusalWhenChildRuntimeHasNoVectorInstructions()
    {
        // Given: Hardware intrinsics are actually disabled for the requested optimized process.
        using OptimizedBackwardProcessContext context = new();

        // When: The existing graph kernel route guard observes the runtime mechanism.
        Assert.Equal(5, await context.Run(disableHardwareIntrinsics: true));

        // Then: The registered predicate explains refusal and no backward artifacts are published.
        OptimizedBackwardFailureTests.RequireFailureReport(context, 5);
        OptimizedForwardFailureTests.RequireNoOutputs(context.Process);
        using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(context.Process.ReportPath));
        Assert.Equal(
            CapabilityRegistry.DotNetOptimizedVectorInstructionRoutePresent.PredicateId,
            report.RootElement.GetProperty("refusal").GetProperty("capability_predicate_id").GetString()
        );
    }
}
