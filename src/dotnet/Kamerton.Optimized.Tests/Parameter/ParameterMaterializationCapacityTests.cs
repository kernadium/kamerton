using System;
using System.IO;
using System.Numerics;
using System.Text.Json;
using System.Text.Json.Nodes;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Engine.Graph;
using Kamerton.Optimized.Engine.Parameter;
using Kamerton.Optimized.Kernels;
using Kamerton.Optimized.Kernels.Simd;
using Kamerton.Optimized.Runner;
using Kamerton.Optimized.Runner.Initialization;
using Kamerton.Optimized.Tests.Executions;
using Kamerton.Optimized.Tests.TrainStep;
using Kamerton.TestSupport.Parameter;
using Xunit;

namespace Kamerton.Optimized.Tests.Parameter;

/// <summary>Known-byte capacity guards are ordering controls, not complete heap measurements.</summary>
public sealed class ParameterMaterializationCapacityTests
{
    /// <summary>
    /// The prepared owner includes every simple per-block destination and RMS statistic before allocating scratch.
    /// </summary>
    [Fact]
    public void ShouldRefuseWorkspaceWhenKnownScratchAndParametersExceedCapacity()
    {
        // Given: a real small graph whose parameter preparation fits but full prediction scratch does not.
        (ConfigurationRecord configuration, OptimizedParameterRegistry parameters) = CreateTinyBf16Fixture();
        ulong parameterBytes = ParameterMaterializationBudget.KnownPredictionBytes(
            configuration.ModelConfiguration,
            sizeof(ushort)
        );
        ulong scratch = OptimizedPredictionWorkspace<BFloat16>.KnownScratchBytes(
            configuration.ModelConfiguration,
            2,
            sizeof(ushort)
        );
        // Nine BF16 destinations x two elements, plus four FP32 statistic arrays of length two.
        Assert.Equal(68UL, scratch);
        OptimizedGraphEngine<BFloat16> owner = new(configuration, parameters, () =>
            new(parameterBytes + scratch - 1, "TEST_ONLY:workspace-limit")
        );
        // When: preparing the actual workspace reaches the same checked capacity boundary.
        MaterializationCapacityException error = Assert.Throws<MaterializationCapacityException>(() =>
            owner.PreparePrediction(new(2, null))
        );
        // Then: refusal names this entire known lower bound, not merely parameter bytes.
        Assert.Contains("Prepared prediction", error.Message, StringComparison.Ordinal);
        Assert.Contains("TEST_ONLY:workspace-limit", error.Message, StringComparison.Ordinal);
    }

    /// <summary>
    /// Batch 8 prepared prediction and training admission charge retained GEMM workspace arrays once per worker.
    /// </summary>
    [Fact]
    public void ShouldChargeRetainedGemmWorkspaceBytesWhenBatchReachesBlockedThreshold()
    {
        // Given: A tiny BF16 graph and independent byte counts for batch 7 (direct) vs batch 8 (blocked GEMM).
        (ConfigurationRecord configuration, OptimizedParameterRegistry parameters) = CreateTinyBf16Fixture();
        ulong parameterBytes = ParameterMaterializationBudget.KnownPredictionBytes(
            configuration.ModelConfiguration,
            sizeof(ushort)
        );
        ulong perBatchTensorAndStatBytes = (9UL * sizeof(ushort)) + (4UL * sizeof(float));
        ulong batch7Base = checked(parameterBytes + (7UL * perBatchTensorAndStatBytes));
        ulong batch8BasePayload = checked(parameterBytes + (8UL * perBatchTensorAndStatBytes));
        int blockedWorkers = ParallelRowExecution.EffectiveDegree(8, maximumDegree: 0);
        ulong independentGemmBytes = checked(
            (ulong)blockedWorkers
            * (
                (ulong)(SimdGemmTileSizes.Mc * SimdGemmTileSizes.Kc)
                + (ulong)(SimdGemmTileSizes.Kc * SimdGemmTileSizes.Nc)
                + (ulong)(SimdGemmTileSizes.Mc * SimdGemmTileSizes.Nc)
            )
            * sizeof(float)
        );
        Assert.Equal(checked((ulong)blockedWorkers * 524_288UL), independentGemmBytes);

        // When: Batch 7 fits at its direct limit while batch 8 is tested at base payload, boundary-1, and boundary.
        OptimizedGraphEngine<BFloat16> directOwner = new(configuration, parameters, () =>
            new(batch7Base, "TEST_ONLY:b7-exact")
        );
        OptimizedGraphEngine<BFloat16> basePayloadOwner = new(configuration, parameters, () =>
            new(batch8BasePayload, "TEST_ONLY:b8-base")
        );
        OptimizedGraphEngine<BFloat16> underLimitOwner = new(configuration, parameters, () =>
            new(checked(batch8BasePayload + independentGemmBytes - 1), "TEST_ONLY:b8-under")
        );
        OptimizedGraphEngine<BFloat16> exactOwner = new(configuration, parameters, () =>
            new(checked(batch8BasePayload + independentGemmBytes), "TEST_ONLY:b8-exact")
        );

        // Then: Batch 7 admits at its direct boundary; batch 8 refuses base/under limits and admits at exact boundary.
        _ = directOwner.PreparePrediction(new(7, null));
        BlockedGemmTrainingAdmissionTests.RequireCapacityRefusal(
            () => basePayloadOwner.PreparePrediction(new(8, null)),
            "Prepared prediction",
            "TEST_ONLY:b8-base"
        );
        BlockedGemmTrainingAdmissionTests.RequireCapacityRefusal(
            () => underLimitOwner.PreparePrediction(new(8, null)),
            "Prepared prediction",
            "TEST_ONLY:b8-under"
        );
        _ = exactOwner.PreparePrediction(new(8, null));
    }

    /// <summary>The graph owner's injected limit precedes actual compute-parameter preparation.</summary>
    [Fact]
    public void ShouldRefusePredictionCapacityWhenPrimaryPreparationHasNotStarted()
    {
        // Given: One small legitimate BF16 weights-only configuration and source registry.
        (ConfigurationRecord configuration, OptimizedParameterRegistry parameters) = CreateTinyBf16Fixture();
        int prepared = 0;
        // When: This same constructor would otherwise invoke its real primary-preparation dependency.
        MaterializationCapacityException error = Assert.Throws<MaterializationCapacityException>(() =>
            new OptimizedGraphEngine<BFloat16>(
                configuration,
                parameters,
                () => new(1, "TEST_ONLY:prediction"),
                _ =>
                {
                    prepared++;
                    throw new InvalidOperationException("primary preparation was reached");
                }
            )
        );
        // Then: The typed guard, not a preparation exception, wins before any counted compute copy.
        Assert.Equal(0, prepared);
        Assert.Contains("TEST_ONLY:prediction", error.Message, StringComparison.Ordinal);
    }

    /// <summary>The real target model is counted in constant work, never materialized here.</summary>
    [Fact]
    public void ShouldAdmitNetwork2WhenKnownBytesFitTheInjectedLimit()
    {
        // Given: The actual16-block model, not a small substitute.
        ModelConfiguration model = new(32, 768, 2048, 16, 1, false, 1.0E-6);
        // When: Only fixed role prototypes are used to estimate known retained bytes.
        ulong known = ParameterMaterializationBudget.KnownInitializationBytes(model);
        // Then: Known clone overlap exceeds one payload without assuming GC liveness.
        Assert.True(known > 302_143_488UL);
        Assert.True(known <= 2UL * 302_143_488UL);
        ParameterMaterializationBudget.RequireInitialization(model, new(8UL << 30, "TEST_ONLY:limit"));
    }

    /// <summary>A legal huge lazy plan does not require enumerating its descriptors.</summary>
    [Fact]
    public void ShouldRefuseKnownBytesWhenHugeLazyPlanExceedsAnInjectedLimit()
    {
        // Given: A legal huge-block model and a tiny LIMIT, not sampled availability.
        ModelConfiguration model = new(1, 1, 1, 100_000_000, 1, false, 1.0E-6);
        // When: Constant-work materialization admission compares its known-byte lower bound.
        MaterializationCapacityException error = Assert.Throws<MaterializationCapacityException>(() =>
            ParameterMaterializationBudget.RequireInitialization(model, new(1, "TEST_ONLY:limit"))
        );
        // Then: The existing typed failure names the derived extent and source.
        Assert.Contains("known-byte lower bound", error.Message, StringComparison.Ordinal);
        Assert.Contains("exceeds limit 1 from TEST_ONLY:limit", error.Message, StringComparison.Ordinal);
    }

    /// <summary>The real initializer consults the capacity guard before sampling any parameter.</summary>
    [Fact]
    public void ShouldRejectMaterializationWhenLimitIsTooSmallBeforeAnyNormalWork()
    {
        // Given: A bounded actual initializer and an injected small runtime limit.
        ConfigurationRecord configuration = ConfigurationValidator.Validate(
            new ConfigurationCandidate(
                ConfigurationRecord.ContractId,
                new(1, 1, 1, 1, 1, false, 1.0E-6),
                null,
                null,
                OptimizedExecutionTestContext.Execution<float>()
            )
        );
        UnitMultiplierNormalMath normal = new();
        // When: The native materialization entry point is used, not a runner-only helper.
        MaterializationCapacityException error = Assert.Throws<MaterializationCapacityException>(() =>
            ParameterInitializer.Initialize(
                configuration,
                OptimizedExecutionTestContext.InitializationInput(0),
                normal,
                () => new(1, "TEST_ONLY:limit")
            )
        );
        // Then: The injected refusal precedes reserve/materialization in this path.
        Assert.Contains("exceeds limit 1 from TEST_ONLY:limit", error.Message, StringComparison.Ordinal);
        Assert.Equal(0, normal.OperationCount);
    }

    /// <summary>Unknown runtime queries do not turn a lawful model into a capability refusal.</summary>
    [Fact]
    public void ShouldKeepAllocatorBackstopWhenCapacityQueryIsUnknown()
    {
        // Given: A legal lazy model whose real allocation is deliberately not requested.
        ModelConfiguration model = new(1, 1, 1, 100_000_000, 1, false, 1.0E-6);
        // When: The optional query supplies no observed limit.
        ParameterMaterializationBudget.RequireInitialization(model, null);
        // Then: No capacity refusal is invented from missing environmental knowledge.
        Assert.Equal(400_000_003, ParameterShapePlan.Create(model).Count);
    }

    /// <summary>Training and prediction derive their own finite bounds before creating owners.</summary>
    [Theory]
    [InlineData(false, Label = "training")]
    [InlineData(true, Label = "prediction")]
    public void ShouldRefuseKnownStorageWhenTrainingOrPredictionExceedsAnInjectedLimit(bool prediction)
    {
        // Given: A real validated training configuration and an explicit small limit.
        using OptimizedTrainStepProcessContext context = new();
        MaterializationLimit limit = new(1, "TEST_ONLY:coordinated-limit");
        // When: The actual training/prediction admission owner receives that limit.
        MaterializationCapacityException error = Assert.Throws<MaterializationCapacityException>(() =>
        {
            if (prediction)
            {
                ParameterMaterializationBudget.RequirePrediction(context.Model, sizeof(ushort), limit);
            }
            else
            {
                MaterializationAdmission.RequireTraining(context.Configuration, () => limit);
            }
        });
        // Then: The capacity-specific failure cannot be mistaken for malformed artifact bytes.
        Assert.Contains("known-byte lower bound", error.Message, StringComparison.Ordinal);
        Assert.Contains("exceeds limit 1 from TEST_ONLY:coordinated-limit", error.Message, StringComparison.Ordinal);
    }

    /// <summary>
    /// Predispatch capacity admission produces a durable failed report, never an unhandled exception.
    /// </summary>
    [Theory]
    [InlineData("train", Label = "train")]
    [InlineData("train-step", Label = "train-step")]
    [InlineData("apply-optimizer", Label = "apply-optimizer")]
    public void ShouldPublishAllocationRefusalWhenTrainingAdmissionExceedsRuntimeCapacity(string verb)
    {
        // Given: Actual network2 and an injected finite limit, independent of the host's query availability.
        using OptimizedTrainStepProcessContext context = new();
        // Only67 descriptors even if a guard regresses: this control must not
        // expand any optimizer address array to test refusal.
        ModelConfiguration huge = new(32, 768, 2048, 16, 1, false, 1.0E-6);
        ConfigurationRecord configuration = ConfigurationRecord.Create(
            huge,
            context.Configuration.WorkloadConfiguration,
            context.Optimizer,
            context.Process.Execution
        );
        MaterializationLimit limit = new(1, "TEST_ONLY:runner");
        Assert.True(ParameterMaterializationBudget.KnownParameterScalars(huge) * sizeof(float) > limit.ByteCount);
        context.Request["verb"] = verb;
        context.Request["configuration"] = JsonNode.Parse(ConfigurationCodec.Serialize(configuration));
        // When: Real runner predispatch reaches RequireTraining before input authentication/materialization.
        string path = Path.Combine(context.Process.DirectoryPath, "request.json");
        File.WriteAllBytes(path, ProtocolJson.Canonicalize(JsonSerializer.SerializeToUtf8Bytes(context.Request)));
        int code = RunnerApplication.Run([verb, "--request", path, "--report", context.Process.ReportPath], () =>
            limit
        );
        // Then: The process returns failed/1 with an authenticated report, not an abort or artifact-format error.
        Assert.Equal(1, code);
        using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(context.Process.ReportPath));
        Assert.Equal("failed", report.RootElement.GetProperty("status").GetString());
        Assert.Equal(
            "allocation_failed",
            report.RootElement.GetProperty("error").GetProperty("reason_code").GetString()
        );
        Assert.Contains(
            "known-byte lower bound",
            report.RootElement.GetProperty("error").GetProperty("message").GetString(),
            StringComparison.Ordinal
        );
        Assert.Empty(report.RootElement.GetProperty("outputs").EnumerateArray());
    }

    /// <summary>A typed optimizer allocation failure in predispatch retains its actual nested cause.</summary>
    [Fact]
    public void ShouldPublishAllocationFailureWhenPredispatchCapacityQueryThrowsTypedOptimizerFailure()
    {
        // Given: A bounded valid request and an injected failure at its predispatch dependency.
        using OptimizedTrainStepProcessContext context = new();
        string path = Path.Combine(context.Process.DirectoryPath, "request.json");
        File.WriteAllBytes(path, ProtocolJson.Canonicalize(JsonSerializer.SerializeToUtf8Bytes(context.Request)));
        // When: The capacity-query dependency surfaces a typed optimizer allocation cause.
        int code = RunnerApplication.Run(
            ["train-step", "--request", path, "--report", context.Process.ReportPath],
            () =>
                throw new OptimizerException(
                    "Optimizer-state resource-layout allocation failed.",
                    new InjectedAllocationException()
                )
        );
        // Then: A failed/1 report preserves both the typed allocation reason and original cause.
        Assert.Equal(1, code);
        using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(context.Process.ReportPath));
        JsonElement error = report.RootElement.GetProperty("error");
        Assert.Equal("allocation_failed", error.GetProperty("reason_code").GetString());
        Assert.Contains(
            "Optimizer-state resource-layout allocation failed.",
            error.GetProperty("message").GetString(),
            StringComparison.Ordinal
        );
        Assert.Contains(
            "TEST_ONLY:layout allocator refused",
            error.GetProperty("message").GetString(),
            StringComparison.Ordinal
        );
        Assert.Empty(report.RootElement.GetProperty("outputs").EnumerateArray());
    }

    private static (ConfigurationRecord Configuration, OptimizedParameterRegistry Parameters) CreateTinyBf16Fixture()
    {
        ConfigurationRecord configuration = ConfigurationValidator.Validate(
            new ConfigurationCandidate(
                ConfigurationRecord.ContractId,
                new(1, 1, 1, 1, 1, false, 1.0E-6),
                null,
                null,
                OptimizedExecutionTestContext.Execution<BFloat16>()
            )
        );
        OptimizedParameterRegistry parameters = ParameterInitializer.Initialize(
            configuration,
            OptimizedExecutionTestContext.InitializationInput(0),
            new UnitMultiplierNormalMath(),
            () => null
        );
        return (configuration, parameters);
    }

    private sealed class InjectedAllocationException() : OutOfMemoryException("TEST_ONLY:layout allocator refused");
}
