using System;
using System.Linq;
using System.Numerics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Diagnostics;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Kernels;
using Kamerton.Optimized.Runner.Diagnostic;
using Kamerton.Optimized.Runner.Executions;
using Kamerton.Optimized.Runner.Training;
using Kamerton.Optimized.Tests.Executions;
using Kamerton.Optimized.Tests.Optimizer;
using Xunit;

namespace Kamerton.Optimized.Tests.Diagnostic;

/// <summary>Actual read-only native evidence, without an invented ordinary inspect codec or runtime signals.</summary>
public sealed class NativeDiagnosticSnapshotTests
{
    /// <summary>
    /// Captures actual fp32 primary values and physical moments on every admitted dtype/optimizer route.
    /// </summary>
    /// <param name="bfloat16">Whether ordinary compute storage is bf16.</param>
    /// <param name="hybrid">Whether eligible moments use the native q8 codec.</param>
    [Theory]
    [InlineData(false, false, Label = "fp32-adamw32")]
    [InlineData(false, true, Label = "fp32-hybrid")]
    [InlineData(true, false, Label = "bf16-adamw32")]
    [InlineData(true, true, Label = "bf16-hybrid")]
    public void ShouldCaptureActualNativeStateWhenRuntimeEvidenceIsAbsent(bool bfloat16, bool hybrid)
    {
        // Given: actual native initialization on the explicitly selected route
        // When: the actual state is captured through its read-only native snapshot port.
        // Then: the selected route retains the asserted native storage evidence.
        if (bfloat16)
        {
            AssertNativeState<BFloat16>(hybrid);
        }
        else
        {
            AssertNativeState<float>(hybrid);
        }
    }

    /// <summary>
    /// Refuses a different admitted configuration rather than presenting it as missing optional evidence.
    /// </summary>
    [Fact]
    public void ShouldRejectConfigurationMismatchWhenNativeSnapshotIdentityDiffers()
    {
        // Given: a real optimizer owner and a different authenticated workload configuration
        OptimizedExecution<float> owner = Create<float>(false);
        AdmittedConfiguration wrong = Admit(owner, new WorkloadConfiguration(2, LossIdentity.MeanSquaredError));

        // When: the ordinary operation receives the supplied control.
        // Then: snapshot admission refuses the identity mismatch without running any operation
        Assert.Throws<DiagnosticException>(() =>
            OptimizedDiagnosticSnapshotFactory.Capture(wrong, owner.TrainingOwner.Snapshot)
        );
        Assert.Equal(0UL, owner.Snapshot.UpdateCount);
    }

    /// <summary>
    /// Graph-only execution supplies real primary evidence without manufacturing an optimizer snapshot.
    /// </summary>
    /// <param name="bfloat16">Whether ordinary compute storage is bf16.</param>
    [Theory]
    [InlineData(false, Label = "fp32")]
    [InlineData(true, Label = "bf16")]
    public void ShouldCaptureGraphParametersWhenNativeOwnerHasNoOptimizer(bool bfloat16)
    {
        // Given: actual graph-only initialization and read-only capture on the selected route
        // When: the ordinary native operation and read-only capture execute.
        // Then: the selected route retains the asserted native evidence.
        if (bfloat16)
        {
            AssertGraphState<BFloat16>();
        }
        else
        {
            AssertGraphState<float>();
        }
    }

    /// <summary>A same-shaped but different admitted route cannot relabel a native graph snapshot.</summary>
    [Fact]
    public void ShouldRejectDifferentRouteWhenCapturingGraphOnlyOwner()
    {
        // Given: an fp32 graph and independently admitted bf16 configuration with identical geometry
        OptimizedExecution<float> owner = OptimizedExecutionTestContext.InitializedGraph<float>(
            OptimizedExecutionTestContext.Model(),
            OptimizedExecutionTestContext.Execution<float>()
        );
        ConfigurationRecord wrong = ConfigurationRecord.Create(
            owner.ModelConfiguration,
            null,
            null,
            OptimizedExecutionTestContext.Execution<BFloat16>()
        );
        byte[] bytes = ConfigurationCodec.Serialize(wrong);
        AdmittedConfiguration admitted = AdmittedConfiguration.Admit(
            bytes,
            bytes.Length,
            ConfigurationCodec.ComputeSha256(bytes)
        );

        // When: the ordinary operation receives the supplied control.
        // Then: the real owner route is required, not merely parameter count or shape
        Assert.Throws<DiagnosticException>(() => OptimizedDiagnosticSnapshotFactory.Capture(admitted, owner));
        Assert.Null(owner.Snapshot.UpdateCount);
    }

    /// <summary>
    /// Detached earlier evidence remains stable after an ordinary native optimizer generation is adopted.
    /// </summary>
    [Fact]
    public void ShouldRetainDetachedEvidenceWhenOrdinaryTrainingAdvancesNativeOwner()
    {
        // Given: an authenticated actual snapshot before any optimizer update
        OptimizedExecution<float> owner = Create<float>(false);
        DiagnosticInspectionRequest before = OptimizedDiagnosticSnapshotFactory.Capture(
            Admit(owner),
            owner.TrainingOwner.Snapshot
        );
        string beforeIdentity = before.EngineSnapshot.SnapshotIdentitySha256;
        Assert.True(before.EngineSnapshot.TryGetParameter(0, out DiagnosticNumericSeries? first));
        double[] firstValues = [.. first.Values];
        TensorViewBinding input = OptimizedExecutionTestContext.View<float>([0.25F, -0.5F, 0.75F, 0.125F], 2, 2);
        WorkloadConfiguration workload = new(2, LossIdentity.MeanSquaredError);

        // When: a real forward/backward/apply advances the native owner, and inspect only reads the new state
        _ = owner.TrainStep(workload, input, OptimizedExecutionTestContext.Target<float>(false), "native-inspect-step");
        DiagnosticInspectionRequest after = OptimizedDiagnosticSnapshotFactory.Capture(
            Admit(owner, workload),
            owner.TrainingOwner.Snapshot
        );

        // Then: the old capture is detached and the new generation has its own authenticated evidence identity
        Assert.Equal(beforeIdentity, before.EngineSnapshot.SnapshotIdentitySha256);
        Assert.Equal(firstValues, first.Values);
        Assert.NotEqual(before.EngineSnapshot.ParameterGenerationId, after.EngineSnapshot.ParameterGenerationId);
        Assert.NotEqual(beforeIdentity, after.EngineSnapshot.SnapshotIdentitySha256);
        Assert.Equal(1UL, owner.Snapshot.UpdateCount);
    }

    private static void AssertNativeState<TStorage>(bool hybrid)
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        OptimizedExecution<TStorage> owner = Create<TStorage>(hybrid);
        OptimizedTrainingSnapshot<TStorage> snapshot = owner.TrainingOwner.Snapshot;
        DiagnosticInspectionRequest request = OptimizedDiagnosticSnapshotFactory.Capture(Admit(owner), snapshot);
        for (int index = 0; index < snapshot.Parameters.Count; index++)
        {
            Assert.True(request.EngineSnapshot.TryGetParameter(index, out DiagnosticNumericSeries? values));
            Assert.Equal(
                snapshot
                    .Parameters[index]
                    .Tensor.BindDirectBinary32("test primary parameter")
                    .Values.ToArray()
                    .Select(value => (double)value),
                values.Values
            );
            Assert.True(
                request.OptimizerSnapshot!.TryGetParameterState(
                    index,
                    out DiagnosticOptimizerParameterSnapshot? moments
                )
            );
            Assert.Equal(values.Count, moments.FirstMoment.Count);
            Assert.All(moments.FirstMoment.Values, value => Assert.Equal(0, value));
            Assert.All(moments.SecondMoment.Values, value => Assert.Equal(0, value));
            Assert.All(moments.FirstBetaProduct.Values, value => Assert.Equal(1, value));
            Assert.All(moments.SecondBetaProduct.Values, value => Assert.Equal(1, value));
        }
        Assert.False(request.EngineSnapshot.TryGetParameterGradient(0, out _));
        Assert.False(request.EngineSnapshot.TryGetPerSampleLosses(out _));
        Assert.Equal(hybrid, request.OptimizerSnapshot!.TryGetFirstMomentCodebook(out _));
        DiagnosticInspection inspection = DiagnosticInspectionOperation.Inspect(request);
        Assert.NotEmpty(inspection.Metrics);
        Assert.Contains(inspection.Metrics, metric =>
            metric.Field.FieldId.Value.EndsWith(".moment_norms", StringComparison.Ordinal)
            && metric.Disposition == DiagnosticEvidenceDisposition.Observed
        );
        Assert.All(
            inspection.Metrics.Where(metric =>
                metric.SubjectId.Level == DiagnosticLevel.PerNeuron
                || metric.Field.FieldId.Value
                    is "diagnostics.raw.v1.per_layer.activation_norm"
                        or "diagnostics.raw.v1.per_layer.gradient_norm"
                        or "diagnostics.raw.v1.per_layer.update_norm"
            ),
            metric => Assert.Equal(DiagnosticEvidenceDisposition.NoEvidence, metric.Disposition)
        );
        Assert.All(
            inspection.Metrics.Where(metric => metric.Disposition == DiagnosticEvidenceDisposition.NoEvidence),
            metric =>
            {
                Assert.Null(metric.RawNumbers);
                Assert.Null(metric.Provenance);
                Assert.NotNull(metric.UnavailableReason);
            }
        );
        Assert.Same(snapshot, owner.TrainingOwner.Snapshot);
        Assert.Equal(0UL, owner.Snapshot.UpdateCount);
    }

    private static OptimizedExecution<TStorage> Create<TStorage>(bool hybrid)
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        return OptimizedExecutionTestContext.InitializedTraining<TStorage>(
            hybrid ? OptimizerFacadeTestContext.HybridModel() : OptimizedExecutionTestContext.Model(),
            OptimizedExecutionTestContext.Execution<TStorage>(),
            hybrid ? OptimizerFacadeTestContext.HybridOptimizer() : OptimizerFacadeTestContext.Optimizer()
        );
    }

    private static void AssertGraphState<TStorage>()
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        OptimizedExecution<TStorage> owner = OptimizedExecutionTestContext.InitializedGraph<TStorage>(
            OptimizedExecutionTestContext.Model(),
            OptimizedExecutionTestContext.Execution<TStorage>()
        );
        OptimizedExecutionSnapshot snapshot = owner.Snapshot;
        DiagnosticInspectionRequest request = OptimizedDiagnosticSnapshotFactory.Capture(Admit(owner), owner);
        ParameterShapePlan plan = ParameterShapePlan.Create(owner.ModelConfiguration);
        for (int index = 0; index < plan.Count; index++)
        {
            Assert.True(request.EngineSnapshot.TryGetParameter(index, out DiagnosticNumericSeries? values));
            Assert.Equal(
                snapshot.Parameters[plan[index].Name.CanonicalName].Values.ToArray().Select(value => (double)value),
                values.Values
            );
        }
        Assert.Null(request.OptimizerSnapshot);
        Assert.Null(snapshot.UpdateCount);
        Assert.Equal(snapshot.ParameterGenerationId.Value, request.EngineSnapshot.ParameterGenerationId);
        DiagnosticInspection inspection = DiagnosticInspectionOperation.Inspect(request);
        Assert.Contains(inspection.Metrics, metric =>
            metric.Field.FieldId.Value.EndsWith(".weight_norm", StringComparison.Ordinal)
            && metric.Disposition == DiagnosticEvidenceDisposition.Observed
        );
        Assert.All(
            inspection.Metrics.Where(metric =>
                metric.Field.FieldId.Value.EndsWith(".moment_norms", StringComparison.Ordinal)
            ),
            metric => Assert.Equal(DiagnosticEvidenceDisposition.NoEvidence, metric.Disposition)
        );
        Assert.Equal(snapshot.ParameterGenerationId, owner.Snapshot.ParameterGenerationId);
    }

    private static AdmittedConfiguration Admit<TStorage>(
        OptimizedExecution<TStorage> owner,
        WorkloadConfiguration? workload = null
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        ConfigurationRecord configuration = ConfigurationRecord.Create(
            owner.ModelConfiguration,
            workload,
            owner.OptimizerConfiguration,
            owner.ExecutionConfiguration
        );
        byte[] bytes = ConfigurationCodec.Serialize(configuration);
        return AdmittedConfiguration.Admit(bytes, bytes.Length, ConfigurationCodec.ComputeSha256(bytes));
    }
}
