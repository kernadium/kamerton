using System;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Threading.Tasks;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Runner.Executions;
using Kamerton.Educational.Runner.Forward;
using Kamerton.Educational.Tests.Backward;
using Kamerton.Educational.Tests.Executions;
using Kamerton.Educational.Tests.Runner;
using Kamerton.RunnerSupport;
using Kamerton.RunnerSupport.Admission;
using Xunit;

namespace Kamerton.Educational.Tests.Forward;

/// <summary>Ordinary executable option-B admission, authentication and final-only publication.</summary>
public sealed class ForwardSequenceOperationTests
{
    /// <summary>
    /// Persistent educational forward may finish below its maximum without relaxing one-shot publication.
    /// </summary>
    [Theory]
    [InlineData(false, 1, 3, Label = "fp32-prefix-below-K")]
    [InlineData(true, 1, 3, Label = "bf16-prefix-below-K")]
    [InlineData(false, 2, 3, Label = "fp32-prefix-final-second-input")]
    [InlineData(true, 2, 3, Label = "bf16-prefix-final-second-input")]
    [InlineData(false, 1, int.MaxValue, Label = "fp32-maximum-session-allowance")]
    [InlineData(true, 1, int.MaxValue, Label = "bf16-maximum-session-allowance")]
    public void ShouldPublishActualPrefixWhenEducationalForwardSessionFinishesEarly(
        bool bfloat16,
        int completed,
        int workLimit
    )
    {
        // Given: One native owner with two authenticated inputs and an immutable declared maximum.
        string control =
            "{\"forward_count\":"
            + workLimit.ToString(CultureInfo.InvariantCulture)
            + ",\"schema\":\"kamerton.forward-sequence-control/v1\"}";
        using ForwardOperationTestContext context = Sequence(bfloat16, control);
        using IOrdinarySessionOperation operation = AdmitPreparedForward(context, workLimit);
        Assert.Equal(workLimit, operation.WorkLimit);
        Assert.Throws<ArgumentException>(operation.Finish);
        // When: Positive actual work finishes while ordinary one-shot Publish still refuses a short prefix.
        operation.Run(completed);
        PreparedForwardSession prepared = Assert.IsType<PreparedForwardSession>(operation);
        Assert.Throws<ArgumentException>(() => prepared.Publish());
        Assert.False(File.Exists(context.ReportPath));
        _ = operation.Finish();
        // Then: The actual last operand determines output; closed publication and source immutability remain enforced.
        float[] actualInput = completed == 1 ? [0.25F, -0.5F, 1.0F, 0.75F] : [-0.5F, 0.25F, 0.75F, 1.0F];
        EducationalExecution reference = EducationalExecution.CreateGraph(
            context.Model,
            EducationalExecutionTestContext.Execution(bfloat16),
            context.ParameterValues
        );
        float[] expected = PredictionTensorValues.ReadLanes(
            reference.Predict(
                new WorkloadConfiguration(2, null),
                EducationalExecutionTestContext.Values(actualInput, 2, 2),
                "actual-prefix-last"
            )
        );
        Assert.Equal(expected, ForwardOperationTestContext.Values(context.ReadOutput("output")));
        Assert.Throws<ArgumentException>(operation.Finish);
        Assert.Throws<ArgumentException>(() => operation.Run(1));
        context.RequireUnchangedInputs();
    }

    /// <summary>
    /// Session allowance parsing keeps the ordinary count boundary and the authenticated K relation separate.
    /// </summary>
    [Theory]
    [InlineData("1", false, Label = "maximum-below-two-inputs")]
    [InlineData("4097", true, Label = "session-only-above-ordinary-cap")]
    [InlineData("2147483647", true, Label = "session-safety-bound")]
    [InlineData("2147483648", false, Label = "above-session-safety-bound")]
    [InlineData("true", false, Label = "boolean-maximum")]
    public void ShouldKeepCountDomainsSeparateWhenForwardSessionAllowanceIsRead(string countText, bool admitted)
    {
        // Given: Exactly two actual input artifacts and one authenticated control-count representation.
        string control = "{\"forward_count\":" + countText + ",\"schema\":\"kamerton.forward-sequence-control/v1\"}";
        using ForwardOperationTestContext context = Sequence(false, control);
        string path = Path.Combine(context.DirectoryPath, "request.json");
        EngineRequest request = ProtocolJson.DeserializeRequest(File.ReadAllBytes(path));
        // When: The session-only reader admits its maximum without changing the ordinary K..4096 reader.
        if (admitted)
        {
            Assert.Equal(
                int.Parse(countText, CultureInfo.InvariantCulture),
                ForwardSequenceContract.SessionWorkLimit(request, path, 2)
            );
        }
        else
        {
            Assert.Throws<ArgumentException>(() => ForwardSequenceContract.SessionWorkLimit(request, path, 2));
        }
        ArgumentException ordinary = Assert.Throws<ArgumentException>(() =>
            ForwardSequenceContract.ForwardCount(request, path, 2)
        );
        // Then: Every selected control remains outside the unchanged ordinary count domain with its original error.
        Assert.Equal("forward control requires its schema and integer K <= N <= 4096.", ordinary.Message);
    }

    /// <summary>Both native scalar storage routes consume the finite input cycle without training state.</summary>
    [Theory]
    [InlineData(false, Label = "fp32-sequence")]
    [InlineData(true, Label = "bf16-sequence")]
    public async Task ShouldPublishOnlyTheFinalOutputWhenTheFiniteInputListCycles(bool bfloat16)
    {
        // Given: Nonzero graph weights, two inputs, reversed transport order and a final SECOND input.
        using ForwardOperationTestContext context = Sequence(
            bfloat16,
            "{\"forward_count\":8,\"schema\":\"kamerton.forward-sequence-control/v1\"}"
        );
        context.Request["inputs"] = new JsonArray([
            .. context.Request["inputs"]!.AsArray().Reverse().Select(input => input!.DeepClone()),
        ]);
        context.SaveRequest();
        // When: The shipped executable runs ordinary forward, not a measurement command.
        RunnerProcessParityTests.ProcessResult result = await RunnerProcessParityTests.RunBuiltAppHost(
            context.DirectoryPath,
            "forward"
        );
        // Then: Only the final compute-dtype prediction is published, with no loss/cache/state side effects.
        BackwardCacheTestContext.RequireSuccess(context, result);
        EducationalExecution control = EducationalExecution.CreateGraph(
            context.Model,
            EducationalExecutionTestContext.Execution(bfloat16),
            context.ParameterValues
        );
        TensorView lastInput = EducationalExecutionTestContext.Values([-0.5F, 0.25F, 0.75F, 1.0F], 2, 2);
        TensorView firstInput = EducationalExecutionTestContext.Values([0.25F, -0.5F, 1.0F, 0.75F], 2, 2);
        float[] expected = PredictionTensorValues.ReadLanes(
            control.Predict(new WorkloadConfiguration(2, null), lastInput, "expected-last")
        );
        Assert.NotEqual(
            PredictionTensorValues.ReadLanes(
                control.Predict(new WorkloadConfiguration(2, null), firstInput, "wrong-first")
            ),
            expected
        );
        Assert.Equal(expected, ForwardOperationTestContext.Values(context.ReadOutput("output")));
        using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(context.ReportPath));
        Assert.Single(report.RootElement.GetProperty("outputs").EnumerateArray());
        Assert.False(File.Exists(context.OutputPath("loss")));
        Assert.False(File.Exists(context.OutputPath("activation_cache")));
        context.RequireUnchangedInputs();
    }

    /// <summary>Malformed count or source roles fail before publication with the configured taxonomy.</summary>
    [Theory]
    [InlineData("zero", 2, Label = "zero-count")]
    [InlineData("short", 2, Label = "count-below-input-list")]
    [InlineData("large", 2, Label = "count-above-bound")]
    [InlineData("unknown", 2, Label = "unknown-control-field")]
    [InlineData("noncanonical", 2, Label = "noncanonical-control")]
    [InlineData("gap", 2, Label = "noncontiguous-input-ordinal")]
    [InlineData("same", 2, Label = "duplicate-input-artifact")]
    public async Task ShouldPublishNoOutputWhenTheForwardSequenceIsInvalid(string mutation, int code)
    {
        // Given: Exactly one malformed count, role, distinctness or authentication join.
        string control = mutation switch
        {
            "zero" => "{\"forward_count\":0,\"schema\":\"kamerton.forward-sequence-control/v1\"}",
            "short" => "{\"forward_count\":1,\"schema\":\"kamerton.forward-sequence-control/v1\"}",
            "large" => "{\"forward_count\":4097,\"schema\":\"kamerton.forward-sequence-control/v1\"}",
            "unknown" => "{\"extra\":true,\"forward_count\":7,\"schema\":\"kamerton.forward-sequence-control/v1\"}",
            "noncanonical" => "{ \"forward_count\":7,\"schema\":\"kamerton.forward-sequence-control/v1\"}",
            _ => "{\"forward_count\":7,\"schema\":\"kamerton.forward-sequence-control/v1\"}",
        };
        using ForwardOperationTestContext context = Sequence(false, control);
        JsonArray inputs = context.Request["inputs"]!.AsArray();
        JsonNode second = inputs.Single(input => input!["name"]!.GetValue<string>() == "step_00000001_input")!;
        if (mutation == "gap")
        {
            second["name"] = "step_00000002_input";
        }
        if (mutation == "same")
        {
            JsonNode first = inputs.Single(input => input!["name"]!.GetValue<string>() == "step_00000000_input")!;
            second["sha256"] = first["sha256"]!.DeepClone();
            second["byte_count"] = first["byte_count"]!.DeepClone();
            second["path"] = first["path"]!.DeepClone();
        }
        context.SaveRequest();
        // When: The executable authenticates and admits this ordinary forward request.
        RunnerProcessParityTests.ProcessResult result = await RunnerProcessParityTests.RunBuiltAppHost(
            context.DirectoryPath,
            "forward"
        );
        // Then: The precise failure class survives and no numerical output is published.
        Assert.Equal(code, result.ExitCode);
        using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(context.ReportPath));
        Assert.Equal(code, report.RootElement.GetProperty("exit_code").GetInt32());
        Assert.Empty(report.RootElement.GetProperty("outputs").EnumerateArray());
        Assert.False(File.Exists(context.OutputPath("output")));
    }

    /// <summary>Control authentication fails before any report or graph output is admitted.</summary>
    [Fact]
    public async Task ShouldPublishNoReportWhenSequenceControlAuthenticationFails()
    {
        // Given: Otherwise valid sequence roles and a planted control digest mismatch.
        using ForwardOperationTestContext context = Sequence(
            false,
            "{\"forward_count\":8,\"schema\":\"kamerton.forward-sequence-control/v1\"}"
        );
        context.Request["inputs"]!
            .AsArray()
            .Single(input => input!["name"]!.GetValue<string>() == ForwardSequenceContract.ControlRole)!["sha256"] =
            new string('0', 64);
        context.SaveRequest();
        // When: The shipped apphost authenticates the request inputs.
        RunnerProcessParityTests.ProcessResult result = await RunnerProcessParityTests.RunBuiltAppHost(
            context.DirectoryPath,
            "forward"
        );
        // Then: Byte authentication refuses before either protocol or numerical publication.
        Assert.Equal(4, result.ExitCode);
        Assert.False(File.Exists(context.ReportPath));
        Assert.False(File.Exists(context.OutputPath("output")));
        context.RequireUnchangedInputs();
    }

    internal static IOrdinarySessionOperation AdmitPreparedForward(ForwardOperationTestContext context, int workLimit)
    {
        context.SaveRequest();
        string requestPath = Path.Combine(context.DirectoryPath, "request.json");
        byte[] bytes = File.ReadAllBytes(requestPath);
        EngineRequest request = ProtocolJson.DeserializeRequest(bytes);
        ArtifactPath.AuthenticateInputs(requestPath, request);
        RunnerInvocation invocation = new("forward", requestPath, context.ReportPath);
        return ForwardOperation
            .PrepareSession(
                invocation,
                request,
                ProtocolJson.CanonicalSha256(bytes),
                ArtifactPath.ResolveOutputPlan(requestPath, context.ReportPath, request),
                ExecutionConfigurationMapper.FromProtocol(request.RequestedExecution),
                workLimit
            )
            .Operation;
    }

    internal static ForwardOperationTestContext Sequence(bool bfloat16, string control)
    {
        ForwardOperationTestContext context = new(bfloat16: bfloat16, nonzeroWeights: true);
        JsonArray inputs = context.Request["inputs"]!.AsArray();
        inputs.Remove(inputs.Single(input => input!["name"]!.GetValue<string>() == "input"));
        context.WritePack(
            "step_00000000_input",
            [ForwardOperationTestContext.Floating("input", [2, 2], [0.25F, -0.5F, 1.0F, 0.75F])]
        );
        context.WritePack(
            "step_00000001_input",
            [ForwardOperationTestContext.Floating("input", [2, 2], [-0.5F, 0.25F, 0.75F, 1.0F])]
        );
        context.WriteArtifact(
            ForwardSequenceContract.ControlRole,
            Encoding.UTF8.GetBytes(control),
            ProtocolConstants.ContractId,
            "application/json"
        );
        context.SaveRequest();
        return context;
    }
}

/// <summary>Measures caller allocations without concurrent test collections.</summary>
[Collection(nameof(SerialAllocationMeasurements))]
[Trait("Category", "Allocation")]
public sealed class ForwardSequenceAllocationTests
{
    /// <summary>Preparation storage follows fixed K/shape, not the largest declared session allowance.</summary>
    [Theory]
    [InlineData(false, Label = "fp32-fixed-preparation-storage")]
    [InlineData(true, Label = "bf16-fixed-preparation-storage")]
    public void ShouldKeepCallerPreparationAllocationBoundedWhenSessionMaximumIsLargest(bool bfloat16)
    {
        // Given: Identical actual graph and two-input shapes under small and maximum session allowances.
        long[] allocated = new long[2];
        int[] limits = [3, int.MaxValue];
        for (int index = 0; index < limits.Length; index++)
        {
            string control =
                "{\"forward_count\":"
                + limits[index].ToString(CultureInfo.InvariantCulture)
                + ",\"schema\":\"kamerton.forward-sequence-control/v1\"}";
            using ForwardOperationTestContext context = ForwardSequenceOperationTests.Sequence(bfloat16, control);
            // When: Caller-thread bytes are counted only around ordinary prepared-owner admission, with no RUN.
            long before = GC.GetAllocatedBytesForCurrentThread();
            using IOrdinarySessionOperation operation = ForwardSequenceOperationTests.AdmitPreparedForward(
                context,
                limits[index]
            );
            allocated[index] = GC.GetAllocatedBytesForCurrentThread() - before;
            Assert.Equal(limits[index], operation.WorkLimit);
            Assert.False(File.Exists(context.ReportPath));
        }
        // Then: Extra decimal metadata does not cause max-proportional managed allocation on the preparation caller.
        Assert.True(
            allocated[1] <= allocated[0] + 64 * 1024,
            $"Caller preparation bytes: small={allocated[0]}, maximum={allocated[1]}."
        );
    }
}
