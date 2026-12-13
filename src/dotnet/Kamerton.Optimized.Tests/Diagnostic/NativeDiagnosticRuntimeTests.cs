using System;
using System.Linq;
using System.Numerics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Diagnostics;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Kernels;
using Kamerton.Optimized.Kernels.Kernel;
using Kamerton.Optimized.Runner.Diagnostic;
using Kamerton.Optimized.Runner.Executions;
using Kamerton.Optimized.Tests.Executions;
using Kamerton.Optimized.Tests.Optimizer;
using Xunit;

namespace Kamerton.Optimized.Tests.Diagnostic;

/// <summary>
/// Actual native cache/gradient read ports, without capture serialization or inferred missing signals.
/// </summary>
public sealed class NativeDiagnosticRuntimeTests
{
    /// <summary>
    /// Captures exact actual compute storage and gradients before and after ordinary cache consumption.
    /// </summary>
    /// <param name="bfloat16">Whether ordinary activation storage is bf16.</param>
    [Theory]
    [InlineData(false, Label = "fp32")]
    [InlineData(true, Label = "bf16")]
    public void ShouldCaptureActualRuntimeValuesWhenOrdinaryForwardAndBackwardExecute(bool bfloat16)
    {
        // Given: ordinary native graph work and read-only capture on the exact dtype route
        // When: the ordinary native operation and read-only capture execute.
        // Then: the selected route retains the asserted native evidence.
        if (bfloat16)
        {
            AssertRuntime<BFloat16>();
        }
        else
        {
            AssertRuntime<float>();
        }
    }

    /// <summary>Equal model shapes and parameter fingerprints cannot admit another owner's actual cache.</summary>
    [Fact]
    public void ShouldRejectForeignCacheWhenNativeOwnersShareShapeAndPrimaryValues()
    {
        // Given: two independent native graphs with equal initial primary bytes
        OptimizedExecution<float> first = Create<float>();
        OptimizedExecution<float> second = Create<float>();
        WorkloadConfiguration workload = new(2, LossIdentity.MeanSquaredError);
        OptimizedExecutionForwardResult<float> forward = Forward(first, workload, "foreign-cache");
        Assert.Equal(first.Snapshot.ParameterGenerationId, second.Snapshot.ParameterGenerationId);

        // When: inspection tries to borrow the other native owner's cache
        Assert.Throws<KernelException>(() =>
            OptimizedDiagnosticSnapshotFactory.Capture(Admit(second, workload), second, forward)
        );

        // Then: refusal has not consumed or restored any ordinary backward authority
        _ = first.Backward(workload, forward, OptimizedExecutionTestContext.Target<float>(false), "foreign-cache");
        Assert.Null(second.Snapshot.UpdateCount);
    }

    /// <summary>A successfully computed gradient cannot be relabeled as belonging to another actual batch.</summary>
    [Fact]
    public void ShouldRejectMixedBatchWhenNativeBackwardDoesNotJoinSuppliedCache()
    {
        // Given: actual backward evidence for batch A and a new native cache for batch B
        OptimizedExecution<float> owner = Create<float>();
        WorkloadConfiguration workload = new(2, LossIdentity.MeanSquaredError);
        OptimizedExecutionForwardResult<float> first = Forward(owner, workload, "batch-a");
        OptimizedExecutionBackwardResult<float> backward = owner.Backward(
            workload,
            first,
            OptimizedExecutionTestContext.Target<float>(false),
            "batch-a"
        );
        OptimizedExecutionForwardResult<float> second = Forward(owner, workload, "batch-b");
        AdmittedConfiguration configuration = Admit(owner, workload);

        // When: the ordinary operation receives the supplied control.
        // Then: supplied mismatched evidence fails, not successful NoEvidence or a fabricated gradient
        Assert.Throws<DiagnosticException>(() =>
            OptimizedDiagnosticSnapshotFactory.Capture(configuration, owner, second, backward)
        );
        Assert.Throws<DiagnosticException>(() =>
            OptimizedDiagnosticSnapshotFactory.Capture(configuration, owner, backward: backward)
        );
        _ = owner.Backward(workload, second, OptimizedExecutionTestContext.Target<float>(false), "batch-b");
    }

    /// <summary>A valid but different explicit workload cannot relabel retained batch evidence.</summary>
    [Fact]
    public void ShouldRejectWrongWorkloadWhenInspectingActualCache()
    {
        // Given: a real two-sample native cache and a different authenticated workload
        OptimizedExecution<float> owner = Create<float>();
        WorkloadConfiguration workload = new(2, LossIdentity.MeanSquaredError);
        OptimizedExecutionForwardResult<float> forward = Forward(owner, workload, "workload-join");
        AdmittedConfiguration wrong = Admit(owner, new WorkloadConfiguration(1, LossIdentity.MeanSquaredError));

        // When: the ordinary operation receives the supplied control.
        // Then: capture refuses without changing the original live cache
        Assert.Throws<KernelException>(() => OptimizedDiagnosticSnapshotFactory.Capture(wrong, owner, forward));
        _ = owner.Backward(workload, forward, OptimizedExecutionTestContext.Target<float>(false), "workload-join");
    }

    /// <summary>Reusing caller batch text cannot substitute a different native invocation's cache.</summary>
    [Fact]
    public void ShouldRejectDifferentCacheWhenBatchTextAndGenerationAreReused()
    {
        // Given: a consumed cache and actual gradients, then another cache under the same caller batch text
        OptimizedExecution<float> owner = Create<float>();
        WorkloadConfiguration workload = new(2, LossIdentity.MeanSquaredError);
        OptimizedExecutionForwardResult<float> first = Forward(owner, workload, "reused-text");
        OptimizedExecutionBackwardResult<float> backward = owner.Backward(
            workload,
            first,
            OptimizedExecutionTestContext.Target<float>(false),
            "reused-text"
        );
        OptimizedExecutionForwardResult<float> second = Forward(owner, workload, "reused-text");
        Assert.Equal(first.BatchIdentity, second.BatchIdentity);
        Assert.Equal(first.ParameterGenerationId, second.ParameterGenerationId);

        // When: the ordinary operation receives the supplied control.
        // Then: exact native source-cache ownership still refuses a mixed-invocation evidence pair
        Assert.Throws<DiagnosticException>(() =>
            OptimizedDiagnosticSnapshotFactory.Capture(Admit(owner, workload), owner, second, backward)
        );
        _ = owner.Backward(workload, second, OptimizedExecutionTestContext.Target<float>(false), "reused-text");
    }

    /// <summary>
    /// Training capture joins actual moments and runtime evidence from the same post-update native generation.
    /// </summary>
    /// <param name="bfloat16">Whether actual compute storage is bf16.</param>
    [Theory]
    [InlineData(false, Label = "fp32")]
    [InlineData(true, Label = "bf16")]
    public void ShouldCaptureTrainingRuntimeWhenActualStateConfigurationMatchesWorkload(bool bfloat16)
    {
        // Given: actual ordinary training followed by read-only evidence capture
        // When: the ordinary native operation and read-only capture execute.
        // Then: the selected route retains the asserted native evidence.
        if (bfloat16)
        {
            AssertTrainingRuntime<BFloat16>();
        }
        else
        {
            AssertTrainingRuntime<float>();
        }
    }

    private static void AssertTrainingRuntime<TStorage>()
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        OptimizedExecution<TStorage> owner = OptimizedExecutionTestContext.InitializedTraining<TStorage>(
            OptimizedExecutionTestContext.Model(),
            OptimizedExecutionTestContext.Execution<TStorage>(),
            OptimizerFacadeTestContext.Optimizer()
        );
        WorkloadConfiguration workload = new(2, LossIdentity.MeanSquaredError);
        _ = owner.TrainStep(
            workload,
            OptimizedExecutionTestContext.View<TStorage>([0.25F, -0.5F, 0.75F, 0.125F], 2, 2),
            OptimizedExecutionTestContext.Target<TStorage>(false),
            "state-workload"
        );
        OptimizedExecutionForwardResult<TStorage> forward = Forward(owner, workload, "training-runtime");
        OptimizedExecutionBackwardResult<TStorage> backward = owner.Backward(
            workload,
            forward,
            OptimizedExecutionTestContext.Target<TStorage>(false),
            "training-runtime"
        );
        DiagnosticInspectionRequest request = OptimizedDiagnosticSnapshotFactory.Capture(
            Admit(owner, workload),
            owner,
            forward,
            backward
        );
        Assert.True(request.EngineSnapshot.TryGetParameterGradient(0, out _));
        Assert.True(request.OptimizerSnapshot!.TryGetParameterState(0, out _));
        Assert.Equal(request.EngineSnapshot.ParameterGenerationId, request.OptimizerSnapshot.ParameterGenerationId);
        _ = DiagnosticInspectionOperation.Inspect(request);
        Assert.Equal(1UL, owner.Snapshot.UpdateCount);
        _ = owner.ApplyOptimizer(backward);
        Assert.Throws<KernelException>(() =>
            OptimizedDiagnosticSnapshotFactory.Capture(Admit(owner, workload), owner, forward, backward)
        );
        Assert.Equal(2UL, owner.Snapshot.UpdateCount);
    }

    private static void AssertRuntime<TStorage>()
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        OptimizedExecution<TStorage> owner = Create<TStorage>();
        WorkloadConfiguration workload = new(2, LossIdentity.MeanSquaredError);
        AdmittedConfiguration configuration = Admit(owner, workload);
        OptimizedExecutionForwardResult<TStorage> forward = Forward(owner, workload, "native-runtime");
        DiagnosticInspectionRequest before = OptimizedDiagnosticSnapshotFactory.Capture(configuration, owner, forward);
        string beforeIdentity = before.EngineSnapshot.SnapshotIdentitySha256;
        AssertCacheValues(before.EngineSnapshot, forward);
        Assert.False(before.EngineSnapshot.TryGetParameterGradient(0, out _));
        OptimizedExecutionBackwardResult<TStorage> backward = owner.Backward(
            workload,
            forward,
            OptimizedExecutionTestContext.Target<TStorage>(false),
            "native-runtime"
        );
        DiagnosticInspectionRequest after = OptimizedDiagnosticSnapshotFactory.Capture(
            configuration,
            owner,
            forward,
            backward
        );
        ParameterShapePlan plan = ParameterShapePlan.Create(owner.ModelConfiguration);
        for (int index = 0; index < plan.Count; index++)
        {
            Assert.True(after.EngineSnapshot.TryGetParameterGradient(index, out DiagnosticNumericSeries? values));
            Assert.Equal(
                backward.Gradients[plan[index].Name.CanonicalName].Values.ToArray().Select(value => (double)value),
                values.Values
            );
        }
        AssertCacheValues(after.EngineSnapshot, forward);
        Assert.Equal(beforeIdentity, before.EngineSnapshot.SnapshotIdentitySha256);
        Assert.NotEqual(beforeIdentity, after.EngineSnapshot.SnapshotIdentitySha256);
        Assert.False(after.EngineSnapshot.TryGetPerSampleLosses(out _));
        Assert.False(after.EngineSnapshot.TryGetLayerSignal(0, DiagnosticLayerSignal.ActivationGradient, out _));
        Assert.False(after.EngineSnapshot.TryGetNeuronSignal(0, DiagnosticNeuronSignal.Gradient, out _));
        DiagnosticInspection inspection = DiagnosticInspectionOperation.Inspect(after);
        Assert.Contains(inspection.Metrics, metric =>
            metric.SubjectId.Level == DiagnosticLevel.PerWeightBlock
            && metric.Field.FieldId.Value.EndsWith(".absolute_mean", StringComparison.Ordinal)
            && metric.Disposition == DiagnosticEvidenceDisposition.Observed
        );
        Assert.All(
            inspection.Metrics.Where(metric =>
                metric.SubjectId.Level == DiagnosticLevel.PerLayer
                && metric.Field.FieldId.Value.EndsWith(".activation_norm", StringComparison.Ordinal)
            ),
            metric => Assert.Equal(DiagnosticEvidenceDisposition.Observed, metric.Disposition)
        );
        Assert.Throws<KernelException>(() =>
            owner.Backward(workload, forward, OptimizedExecutionTestContext.Target<TStorage>(false), "native-runtime")
        );
        Assert.Null(owner.Snapshot.UpdateCount);
    }

    private static void AssertCacheValues<TStorage>(
        IReadOnlyDiagnosticEngineSnapshot snapshot,
        OptimizedExecutionForwardResult<TStorage> forward
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        for (int index = 0; index < forward.ActivationCache!.Blocks.Count; index++)
        {
            Assert.True(
                snapshot.TryGetNeuronSignal(
                    index,
                    DiagnosticNeuronSignal.Activation,
                    out DiagnosticNumericMatrix? activation
                )
            );
            Assert.Equal(
                forward
                    .ActivationCache.Blocks[index]
                    .GatedActivation.Values.ToArray()
                    .Select(value => double.CreateChecked(value)),
                activation.Values.Values
            );
            Assert.True(
                snapshot.TryGetNeuronSignal(
                    index,
                    DiagnosticNeuronSignal.GatePreactivation,
                    out DiagnosticNumericMatrix? gate
                )
            );
            Assert.Equal(
                forward
                    .ActivationCache.Blocks[index]
                    .SwiGlu.GateProjection.Values.ToArray()
                    .Select(value => double.CreateChecked(value)),
                gate.Values.Values
            );
            FloatTensor<TStorage> residual =
                index + 1 < forward.ActivationCache.Blocks.Count
                    ? forward.ActivationCache.Blocks[index + 1].Normalization.ResidualStream
                    : forward.ActivationCache.FinalActivation.Normalization.ResidualStream;
            Assert.True(
                snapshot.TryGetLayerSignal(index, DiagnosticLayerSignal.Activation, out DiagnosticNumericMatrix? layer)
            );
            Assert.Equal(residual.Values.ToArray().Select(value => double.CreateChecked(value)), layer.Values.Values);
        }
        Assert.True(
            snapshot.TryGetLayerSignal(
                forward.ActivationCache.Blocks.Count,
                DiagnosticLayerSignal.Activation,
                out DiagnosticNumericMatrix? final
            )
        );
        Assert.Equal(
            forward
                .ActivationCache.FinalActivation.Normalized.Values.ToArray()
                .Select(value => double.CreateChecked(value)),
            final.Values.Values
        );
    }

    private static OptimizedExecution<TStorage> Create<TStorage>()
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        ModelConfiguration model = OptimizedExecutionTestContext.Model();
        return OptimizedExecution.CreateGraph<TStorage>(
            model,
            OptimizedExecutionTestContext.Execution<TStorage>(),
            OptimizedExecutionTestContext.Parameters(model)
        );
    }

    private static OptimizedExecutionForwardResult<TStorage> Forward<TStorage>(
        OptimizedExecution<TStorage> owner,
        WorkloadConfiguration workload,
        string batch
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        return owner.Forward(
            workload,
            OptimizedExecutionTestContext.View<TStorage>([0.25F, -0.5F, 0.75F, 0.125F], 2, 2),
            batch,
            OptimizedExecutionTestContext.Target<TStorage>(false),
            retainActivationCache: true
        );
    }

    private static AdmittedConfiguration Admit<TStorage>(
        OptimizedExecution<TStorage> owner,
        WorkloadConfiguration workload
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
